"""Stage38: actual full-prefix derivatives, transport and bounded proposals."""
import argparse
from dataclasses import replace,asdict
import json,math,random,itertools
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from transformers import AutoTokenizer
from embedded_experts import ExpertQwen,tensor_hashes
from isolated_writer import configure_writer,attach_donors,evaluate_writer,weak_side_changes
from prefix_transport import prefix_graph,source_states,full_margins,bounded_direction,physical_endpoint
from train_role_gain import with_gain
from train_role_readout import prefix_state
from probe_role_transfer import prepare_transfer_pairs
from conditional_readout import conditional_gate
from train_source_targets import decision_summary
from probe_expert_readout import digest,ids_digest
from expert_data import encode_expert_row,encode_expert_prompt
from train_experts import row_loss
from sample_experts import generate
from probe_expert_memory import probe


def main():
    p=argparse.ArgumentParser()
    for n in ('model','start','cases','replay','acceptance','frozen','writer','reference','previous-metrics','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',default='cuda');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    def write(n,v):(a.output/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    def emit(**v):print(json.dumps(v),flush=True)
    torch.manual_seed(2026120238);random.seed(2026120238)
    # FP32 auxiliary finite differences require actual FP32 matmul, not TF32.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=ExpertQwen.from_pretrained(a.model,dtype='auto',attn_implementation='sdpa').to(a.device).eval()
    model.experts=with_gain(model.experts);model.expert_config=model.experts.config
    block=model.experts;initial=load_file(str(a.start),device=a.device);block.load_state_dict(initial,strict=True)
    body=tensor_hashes(model.base);head32=model.base.lm_head.weight.detach().float()
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    data=json.loads(a.cases.read_text());replay=json.loads(a.replay.read_text());acceptance=json.loads(a.acceptance.read_text())
    assert len(data['train'])==16 and len(data['validation'])==4 and len(replay)==8
    train,ta=prepare_transfer_pairs(model,tokenizer,data['train'],a.device);attach_donors(train)
    write('prefix-audit.json',ta)
    # Durable frozen features: the same inputs are used by both derivative paths.
    cache={}
    for i,item in enumerate(train):
        for k,q in enumerate(item['alternatives']):
            for name in ('raw','source','mask'):cache[f'{i}.{k}.{name}']=q[name].cpu().contiguous()
    save_file(cache,str(a.output/'features.safetensors'))
    write('feature-items.json',[dict(id=x['id'],pair=x['pair'],role=x['role'],source_sha256=x['source_sha256'],donor_sha256=x['donor_sha256'],alternatives=[{k:v for k,v in q.items() if not torch.is_tensor(v)} for q in x['alternatives']]) for x in train])
    baseline=evaluate_writer(model,train,head32);write('train-parent.json',{**baseline,**decision_summary(baseline)})
    reference=json.loads(a.reference.read_text());parity=[]
    for old,new in zip(reference['rows'],baseline['rows']):
        assert old['id']==new['id']
        parity.append(dict(id=old['id'],own_error=new['native']['margin']-old['native']['margin'],donor_error=new['native']['swapped_margin']-old['native']['swapped_margin']))
    write('parent-reproduction.json',parity)
    if any(r['own_error']!=0 or r['donor_error']!=0 for r in parity):raise RuntimeError('Native parent reproduction differs')
    configure_writer(block,True)
    names=[n for n,v in block.named_parameters() if v.requires_grad];params=[v for n,v in block.named_parameters() if v.requires_grad]
    sizes=[v.numel() for v in params]
    def flat_state(state):return torch.cat([state[n].flatten() for n in names])
    def install(delta,alpha=1.):
        block.load_state_dict(initial,strict=True)
        with torch.no_grad():
            for n,d in zip(names,delta.split(sizes)):
                getattr(block,n).copy_(physical_endpoint(initial[n],d.reshape_as(initial[n]),alpha))
    def snapshot():return {n:v.detach().clone() for n,v in block.state_dict().items()}
    def save(name):
        path=a.output/name;path.mkdir(exist_ok=True)
        save_file({n:v.detach().cpu().contiguous() for n,v in block.state_dict().items()},str(path/'experts.safetensors'))
        (path/'expert_config.json').write_text(json.dumps(asdict(block.config),indent=2))
    saved={arm:load_file(str(getattr(a,arm)),device=a.device) for arm in ('frozen','writer')}
    deltas={arm:flat_state(s).double()-flat_state(initial).double() for arm,s in saved.items()}
    endpoint_audit=[]
    for arm,delta in deltas.items():
        install(delta)
        assert all(torch.equal(v,saved[arm][n]) for n,v in block.state_dict().items())
        endpoint_audit.append(dict(arm=arm,all_tensors_exact=True))
    write('physical-endpoints.json',endpoint_audit)
    block.load_state_dict(initial,strict=True)
    # Every block's unit is its realized stage37 writer endpoint L2 movement.
    scales=torch.cat([torch.full((size,),max(float((saved['writer'][n]-initial[n]).norm()),1e-8),device=a.device) for n,size in zip(names,sizes)])
    write('parameter-map.json',dict(names=names,sizes=sizes,scales={n:float(scales[sum(sizes[:i])]) for i,n in enumerate(names)},total=sum(sizes)))
    native_grad=[];state_audit=[];jac={};margin_values=None
    for detached in (False,True):
        mode='detached' if detached else 'full';rows=[];values=[]
        for i,item in enumerate(train):
            if not detached:
                q=item['alternatives'][0];native=block(q['raw'][:,:q['cut']],q['mask'][:,:q['cut']],memory_hidden=q['source'][:,:q['cut']])[1]
                graph=prefix_graph(block,q)
                assert torch.equal(native.user,graph.user) and torch.equal(native.working,graph.working)
                # Independent full native execution versus state-only replay graph.
                if i<2:
                    w=torch.arange(graph.working.numel(),device=a.device).reshape_as(graph.working)/graph.working.numel()
                    ng=torch.autograd.grad((native.user+native.working*w).sum(),params,allow_unused=True)
                    gg=torch.autograd.grad((graph.user+graph.working*w).sum(),params,allow_unused=True)
                    errors={}
                    for n,v,x,y in zip(names,params,ng,gg):
                        x=torch.zeros_like(v) if x is None else x;y=torch.zeros_like(v) if y is None else y
                        torch.testing.assert_close(x,y,rtol=3e-5,atol=2e-6);errors[n]=float((x-y).abs().max())
                    state_audit.append(dict(id=item['id'],bank_exact=True,working_exact=True,gradient_error=errors))
                del native,graph
            m=full_margins(model,item,head32,detached_working=detached)
            values.append(m.detach())
            for side in range(2):
                gs=torch.autograd.grad(m[side],params,retain_graph=side==0,allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(v) if g is None else g).flatten() for v,g in zip(params,gs)]).detach())
            if i<2:
                mn=full_margins(model,item,head32,detached_working=detached,precision='native')
                for side in range(2):
                    gs=torch.autograd.grad(mn[side],params,retain_graph=side==0,allow_unused=True)
                    gn=torch.cat([(torch.zeros_like(v) if g is None else g).flatten() for v,g in zip(params,gs)])
                    gf=rows[-2+side]
                    native_grad.append(dict(path=mode,id=item['id'],side=side,native=float(mn[side].detach()),aux=float(m[side].detach()),native_gradient_norm=float(gn.norm()),aux_gradient_norm=float(gf.norm()),difference_norm=float((gn-gf).norm())))
            emit(phase='jacobian',path=mode,item=i+1,total=len(train))
        jac[mode]=torch.stack(rows);v=torch.stack(values)
        if margin_values is None:margin_values=v
        else:assert torch.equal(v,margin_values)
    save_file({**{k:v.cpu().contiguous() for k,v in jac.items()},'margins':margin_values.cpu(),'scales':scales.cpu()},str(a.output/'jacobian.safetensors'))
    write('state-gradient-parity.json',state_audit);write('native-gradient-rounding.json',native_grad)
    write('jacobian-comparison.json',[dict(id=x['id'],side=side,full_norm=float(jac['full'][2*i+side].norm()),detached_norm=float(jac['detached'][2*i+side].norm()),difference_norm=float((jac['full'][2*i+side]-jac['detached'][2*i+side]).norm()),cosine=float(torch.nn.functional.cosine_similarity(jac['full'][2*i+side],jac['detached'][2*i+side],dim=0))) for i,x in enumerate(train) for side in range(2)])
    model.requires_grad_(False)
    @torch.no_grad()
    def matrix(items=train):return torch.stack([full_margins(model,x,head32) for x in items])
    # Small symmetric smooth differences and actual native endpoint interpolation.
    transport=[]
    for arm,delta in deltas.items():
        fd=[]
        for eps in (.001,.01):
            install(delta,eps);plus=matrix();install(delta,-eps);minus=matrix()
            measured=(plus-minus)/(2*eps);pred=(jac['full'].double()@delta).reshape_as(measured)
            fd.append(dict(epsilon=eps,max_error=float((measured-pred).abs().max()),rms_error=float((measured-pred).square().mean().sqrt()),predicted_rms=float(pred.square().mean().sqrt()),measured=measured.tolist(),predicted=pred.tolist()))
        for fraction in (.25,.5,1.):
            install(delta,fraction);actual=matrix();native=evaluate_writer(model,train,head32)
            write(f'transport-{arm}-{fraction}.json',native)
            transport.append(dict(arm=arm,fraction=fraction,aux_actual=actual.tolist(),aux_parent=margin_values.tolist(),full_prediction=(margin_values+(jac['full'].double()@delta).reshape_as(margin_values)*fraction).tolist(),detached_prediction=(margin_values+(jac['detached'].double()@delta).reshape_as(margin_values)*fraction).tolist(),weak=weak_side_changes(baseline,native)))
        write(f'finite-difference-{arm}.json',fd)
    write('transport.json',transport)
    # Match the entire readout subvector norm, remove writer movement in both.
    read_names={'memory_read','router_memory','output'}
    read_mask=torch.cat([torch.full((size,),n in read_names,device=a.device,dtype=torch.bool) for n,size in zip(names,sizes)])
    read_deltas={k:v*read_mask for k,v in deltas.items()};target=min(float(v.norm()) for v in read_deltas.values())
    for arm,delta in read_deltas.items():
        install(delta,target/float(delta.norm()));r=evaluate_writer(model,train,head32)
        write('matched-readout-'+arm+'.json',dict(target_norm=target,original_norm=float(delta.norm()),**r,weak=weak_side_changes(baseline,r)))
    # Frozen/changed bank, working and suffix factorial: exact endpoint effects.
    factorial=[]
    block.load_state_dict(initial,strict=True)
    with torch.no_grad():old_states=[source_states(model,x) for x in train]
    for arm,state in saved.items():
        block.load_state_dict(state,strict=True)
        with torch.no_grad():new_states=[source_states(model,x) for x in train]
        for bank_new,work_new,suffix_new in itertools.product((False,True),repeat=3):
            block.load_state_dict(state if suffix_new else initial,strict=True)
            values=[]
            with torch.no_grad():
                for i,item in enumerate(train):
                    banks=new_states[i] if bank_new else old_states[i];works=new_states[i] if work_new else old_states[i]
                    hybrid=tuple(replace(w,user=b.user) for w,b in zip(works,banks))
                    values.append(full_margins(model,item,head32,states=hybrid).tolist())
            factorial.append(dict(arm=arm,bank_new=bank_new,working_new=work_new,suffix_new=suffix_new,aux_margins=values))
        emit(phase='factorial',arm=arm)
    write('state-factorial.json',factorial)
    previous=[json.loads(line) for line in a.previous_metrics.read_text().splitlines()]
    write('clipping-replay.json',[dict(arm=x['arm'],step=x['step'],preclip=x['gradient_norm'],scale=min(1.,1./(x['gradient_norm']+1e-6)),readout_before={n:x['gradient_norms'][n] for n in read_names},readout_after={n:x['gradient_norms'][n]*min(1.,1./(x['gradient_norm']+1e-6)) for n in read_names}) for x in previous if x['event']=='train'])
    # Choose ridge using TRAIN linear predictions only; retain all proposals.
    def linear_key(m):
        good=(m[:,0]>0)&(m[:,1]<0)
        parent=margin_values
        retained=bool(((m[:,0]>0)|(parent[:,0]<=0)).all() and ((m[:,1]<0)|(parent[:,1]>=0)).all())
        contrast=(m[:,0]-m[:,1])/2;centre=(parent[:,0]+parent[:,1])/2
        same=good & (contrast>centre.abs())
        pairs=sum(bool(same[i:i+2].all()) for i in range(0,len(same),2))
        weak=torch.minimum(m[:,0],-m[:,1]);oldweak=torch.minimum(parent[:,0],-parent[:,1])
        return (int(retained),pairs,int(good.sum()),int((weak>oldweak).sum()),float(weak.mean()))
    proposals=[];chosen={}
    for mode,j in jac.items():
        options=[]
        for ridge in (1e-6,1e-4,1e-2,1.):
            delta,info=bounded_direction(j,margin_values,scales,ridge,radius=8.)
            pred=torch.tensor(info['predicted'],device=a.device)
            key=linear_key(pred);options.append((key,delta,info));proposals.append(dict(path=mode,ranking=list(key),**info))
        key,delta,info=max(options,key=lambda x:x[0])
        # Freeze the rounded endpoint, then use its exact physical displacement.
        endpoint=physical_endpoint(flat_state(initial),delta)
        chosen[mode]=endpoint.double()-flat_state(initial).double()
    write('proposals.json',proposals)
    save_file({k:v.cpu() for k,v in chosen.items()},str(a.output/'directions.safetensors'))
    gains=[]
    for gain in (.125,.5,1.,2.,4.,8.):
        block.load_state_dict(initial,strict=True)
        with torch.no_grad():block.log_output_gain.fill_(math.log(gain))
        result=evaluate_writer(model,train,head32);gains.append(result);write('gain-'+str(gain)+'.json',result)
    encoded=[encode_expert_row(tokenizer,r,3072) for r in replay]
    def replay_loss():
        with torch.no_grad():return sum(float(row_loss(model,r,kl_weight=.1)[0]) for r in encoded)/len(encoded)
    block.load_state_dict(initial,strict=True);parent_replay=replay_loss()
    candidate_states={};candidates=[]
    validation,va=prepare_transfer_pairs(model,tokenizer,data['validation'],a.device);attach_donors(validation)
    write('validation-parent.json',evaluate_writer(model,validation,head32));write('validation-prefix-audit.json',va)
    for mode,delta in chosen.items():
        for fraction in (.25,.5,1.):
            name=f'{mode}-{fraction}';install(delta,fraction);save(name)
            if any(not torch.equal(v,initial[n]) for n,v in block.state_dict().items() if n not in names):raise RuntimeError('Frozen expert changed')
            result=evaluate_writer(model,train,head32);gate=conditional_gate(baseline,result,gains);weak=weak_side_changes(baseline,result)
            retained_donor=weak['donor_lost']==0;loss=replay_loss()
            passed=gate['pass_gate'] and retained_donor and loss<=parent_replay*1.05
            candidate=dict(name=name,path=mode,fraction=fraction,gate=gate,weak=weak,replay_loss=loss,parent_replay_loss=parent_replay,donor_preserved=retained_donor,preflight_passed=passed,**decision_summary(result))
            candidates.append(candidate);write('train-'+name+'.json',result)
            write('validation-'+name+'.json',evaluate_writer(model,validation,head32))
            if passed:candidate_states[name]=snapshot()
            emit(phase='candidate',**candidate)
    write('candidates.json',candidates)
    # The smallest passing full-prefix step is chosen on TRAIN; validation never ranks it.
    eligible=[c for c in candidates if c['path']=='full' and c['preflight_passed']]
    selected=min(eligible,key=lambda c:c['fraction'])['name'] if eligible else None
    write('selection.json',dict(reading_endpoint=selected,primary_promoted=False,criterion='smallest full-prefix TRAIN pass; validation not used'))
    replies=(a.output/'replies.jsonl').open('x');count=0;prefixes=[]
    if selected:
        for arm,state,mode in [('stage7',initial,'base'),('parent',initial,'experts'),(selected,candidate_states[selected],'experts')]:
            block.load_state_dict(state,strict=True)
            def answer(row,group,mode=mode):
                nonlocal count
                prompt=encode_expert_prompt(tokenizer,row,3072);r=generate(model,tokenizer,row,seed=row['seed'],mode=mode,max_new_tokens=192)
                replies.write(json.dumps({**row,'arm':arm,'group':group,'mode':mode,'prefix_sha256':ids_digest(prompt['input_ids']),**r},ensure_ascii=False)+'\n');replies.flush();count+=1
                return r
            for scene in acceptance['fresh']:
                history=[]
                for t,q in enumerate(scene['turns']):
                    row=dict(id=scene['id']+f'-{t}',scene=scene['id'],turn=t,language=scene['language'],history=list(history),question=q,seed=scene['seed']+t,**scene['facts'].get(str(t),{}))
                    r=answer(row,'fresh')
                    if arm=='stage7' and t in scene['matched_turns']:prefixes.append(row)
                    history.extend([dict(role='user',content=q),dict(role='assistant',content=r['text'])])
            for row in acceptance['style']:answer(row,'style')
            if arm!='stage7':
                for row in prefixes:answer(row,'matched-stage7-prefix')
            if arm==selected:
                for row in prefixes:answer(row,'matched-memory-off','memory-off')
    replies.close()
    invariance={}
    for arm,state in [('parent',initial)]+([(selected,candidate_states[selected])] if selected else []):
        block.load_state_dict(state,strict=True);invariance[arm]=[probe(model,tokenizer,s,True) for s in acceptance['invariance']]
    write('bank-invariance.json',invariance)
    if tensor_hashes(model.base)!=body:raise RuntimeError('Frozen body changed')
    write('run.json',dict(stage=38,seed=2026120238,primary_language='en',frozen_features_sha256=digest(a.output/'features.safetensors'),inputs={n:digest(getattr(a,n)) for n in ('start','cases','replay','acceptance','frozen','writer','reference')},names=names,parameters=sum(sizes),production_precision_changed=False,tf32=False,normalized_radius=8.,ridges=[1e-6,1e-4,1e-2,1.],fractions=[.25,.5,1.]))
    write('completed.json',dict(stage=38,body_tensors_preserved=len(body),jacobian_rows=64,parameters=sum(sizes),candidate_points=6,optimizer_steps=0,replies=count,reading_endpoint=selected,primary_promoted=False))


if __name__=='__main__':main()
