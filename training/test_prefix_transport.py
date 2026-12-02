import unittest
from dataclasses import replace
import torch
from embedded_experts import EmbeddedExperts, ExpertConfig
from prefix_transport import prefix_graph, bounded_direction, physical_endpoint


class PrefixTransportTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38); torch.set_num_threads(1)
        self.b = EmbeddedExperts(ExpertConfig(12,experts=2,rank=3,format_version=3,max_output_gain=8))
        with torch.no_grad():
            self.b.output.normal_(0,.1); self.b.retain.normal_(0,.1); self.b.write.normal_(0,.1)
        self.p = dict(raw=torch.randn(1,11,12),source=torch.randn(1,11,12),
            mask=torch.tensor([[False,True,True,False,True,False,False,True,True,False,False]]),cut=11)

    def test_native_state_and_full_gradient_parity(self):
        p=self.p
        native=self.b(p['raw'],p['mask'],memory_hidden=p['source'])[1]
        replay=prefix_graph(self.b,p)
        self.assertTrue(torch.equal(native.user,replay.user))
        self.assertTrue(torch.equal(native.working,replay.working))
        names=('source','retain','write','retain_bias','write_bias','memory_read','input','recurrence')
        params=[getattr(self.b,n) for n in names]
        wu,ww=torch.randn_like(native.user),torch.randn_like(native.working)
        a=torch.autograd.grad((native.user*wu+native.working*ww).sum(),params)
        b=torch.autograd.grad((replay.user*wu+replay.working*ww).sum(),params)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=2e-6,atol=2e-7)

    def test_full_working_derivative_matches_finite_change(self):
        self.b.double();self.p['raw']=self.p['raw'].double();self.p['source']=self.p['source'].double()
        weight=torch.randn(1,2,3,dtype=torch.double)
        def loss():return (prefix_graph(self.b,self.p).working*weight).sum()
        direction=torch.randn_like(self.b.memory_read)
        derivative=(torch.autograd.grad(loss(),self.b.memory_read)[0]*direction).sum()
        old=self.b.memory_read.detach().clone();eps=1e-5
        with torch.no_grad():
            self.b.memory_read.copy_(old+eps*direction);plus=loss()
            self.b.memory_read.copy_(old-eps*direction);minus=loss()
            self.b.memory_read.copy_(old)
        torch.testing.assert_close(derivative,(plus-minus)/(2*eps),rtol=2e-6,atol=1e-8)

    def test_donor_intervention_keeps_actual_working_graph(self):
        state=prefix_graph(self.b,self.p);donor=replace(state,user=-state.user)
        self.assertIs(donor.working,state.working)
        self.assertTrue(donor.working.requires_grad)
        gradient=torch.autograd.grad(donor.working.sum(),self.b.memory_read)[0]
        self.assertGreater(float(gradient.norm()),0)

    def test_bounded_direction_uses_both_source_sides(self):
        j=torch.eye(4);m=torch.tensor([[2.,1.],[-1.,-2.]])
        delta,info=bounded_direction(j,m,torch.ones(4),1e-5,radius=8.)
        prediction=m+delta.reshape(2,2)
        self.assertTrue((prediction[:,0]>0).all());self.assertTrue((prediction[:,1]<0).all())
        self.assertLessEqual(info['normalized_norm'],8.)
        _,small=bounded_direction(j,m,torch.ones(4),1e-5,radius=.1)
        self.assertLessEqual(small['normalized_norm'],.10000001)

    def test_exact_endpoint_survives_sign_changes(self):
        torch.manual_seed(38)
        parent=torch.randn(10000)*.01;end=torch.randn(10000)*.01
        delta=end.double()-parent.double()
        self.assertTrue(torch.equal(physical_endpoint(parent,delta),end))
        self.assertTrue(torch.equal(physical_endpoint(parent,delta,0),parent))


if __name__=='__main__':unittest.main()
