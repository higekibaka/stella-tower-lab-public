"""Root-shared 4,823,042 parameter critic on the existing CUDA transport.

The 958 columns are a transport layout, not a learned flat MLP input. Public
root features are projected once per root, and selected-role post-action
features are computed on device. This retains the CUDA simulator, compact
rows, pinned/resident corpora and FP32 action heads.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .features import _slices as S, PHASES, RETURNS, KINDS, THRESHOLDS, OPTIONS
from .vendor import stella_sim as sim

ARCHITECTURE = 'dango_root_shared_4823042_r6_v1'
MODEL_VERSION = 'stella_structured_q_r1'
PARAMETER_COUNT = 4_823_042
PACKED_PUBLIC_DIM = 1092
LINEAR_SPECS = {
 'role_0':(140,256),'role_1':(256,256),
 'global_0':(310,512),'global_1':(512,256),
 'context_0':(1754,1024),'context_1':(1024,512),
 'root_projection':(1242,384),'action_projection':(754,384),
 'action_0':(384,256),'action_1':(256,128),'action_2':(128,1),
 'offset_0':(1242,128),'offset_1':(128,1),
 'residual_0_0':(512,1024),'residual_0_1':(1024,512)}


def initialize_parameters(seed=0):
    rng=np.random.default_rng(seed); params={}
    for key,(a,b) in LINEAR_SPECS.items():
        params[key+'_W']=(rng.standard_normal((a,b))*math.sqrt(2/a)).astype(np.float32)
        params[key+'_b']=np.zeros(b,np.float32)
    params['residual_gamma']=np.ones(512,np.float32)
    # A fresh student starts at the known immediate reward; all layers train.
    params['action_2_W'].fill(0);params['offset_1_W'].fill(0)
    assert sum(x.size for x in params.values())==PARAMETER_COUNT
    return params


class PublicProjector(nn.Module):
    """Exact structural projection from the public CUDA feature transport."""
    def __init__(self):
        super().__init__()
        def buf(name,value,dtype=torch.float32):
            self.register_buffer(name,torch.as_tensor(value,dtype=dtype),persistent=False)
        buf('targets',np.arange(7).reshape(1,1,1,7,1))
        buf('levels',np.arange(1,7).reshape(1,1,1,1,6))
        buf('thresholds',THRESHOLDS)
        buf('prices',sim.PRICES)
        buf('drink_prices',list(sim.DRINK_PRICES)*2)
        buf('role_cutoff',[6,5,5]);buf('role_multiplier',[4,3,3])
        bonus=np.asarray([[0 if g>=5 else min(3*(f+1),10)/10 for f in range(4)] for g in range(6)],np.float32)
        buf('bonus_probability',bonus.ravel())
        route=[]
        for node in range(len(sim.ROUTE)+2):
            tail=sim.ROUTE[max(0,node-1):];kinds=('BATTLE','CORE','EXTRA','EVENT','DRAW','SHOP')
            route.append([sum(v[0]==k for v in tail)/46 for k in kinds]+
                [next((j/46 for j,v in enumerate(tail,1) if v[0]==k),1.) for k in kinds])
        buf('route_table',route)
        outcomes={oid:row[2][oid][1] for row in sim.EVENT_DATA.values() for oid in row[2]}
        branches=max(len(v) for v in outcomes.values());p=np.zeros((len(OPTIONS),branches));d=p.copy()
        for i,oid in enumerate(OPTIONS):
            for j,(n,den,delta,_,_) in enumerate(outcomes[oid]):p[i,j]=n/den;d[i,j]=delta
        buf('event_probability',p);buf('event_delta',d)
        buf('main_flag',[[1],[0],[0]])
        buf('summary_scale',[9,54,54,54,9,54,9,6])
        buf('semantic_number_columns',[0,1,3,4,5],torch.long)

    def part(self,x,key):return x[...,S[key]]
    def weights(self,inventory):
        owned=inventory.sum((2,3,4))
        return self.role_multiplier*(30*(self.role_cutoff-owned).clamp(0,4)-10).clamp(1,100)

    def enhance(self,inventory,belief):
        eligible=(self.levels<6).to(inventory.dtype)
        m=(inventory*eligible).sum((1,2,3,4))
        u=(inventory*eligible*(self.targets>self.levels)).sum((1,2,3,4))
        v=(inventory*eligible*((self.targets-self.levels)>=2)).sum((1,2,3,4))
        p=(belief*self.bonus_probability).sum(-1);k=m.clamp_max(3)
        def avoid(n):
            out=torch.ones_like(m)
            for j in range(3):out=out*torch.where(k>j,(n-j).clamp_min(0)/(m-j).clamp_min(1),1.)
            return out
        p0=avoid(m-u);p2=p*(1-avoid(m-v));p1=(1-p0-p2).clamp_min(0)
        return torch.stack((p0,p1,p2,(1-p0+p2)/2,p,m/36,u/36,v/36),-1)

    def roots(self,x):
        n=len(x);inv=self.part(x,'inventory').reshape(n,3,2,7,6)*9
        roles=torch.cat((self.part(x,'inventory').reshape(n,3,84),
            self.part(x,'ordered_pools').reshape(n,3,24),
            self.part(x,'original_histogram').reshape(n,3,14),
            self.part(x,'inventory_summary').reshape(n,3,16),
            self.main_flag.expand(n,-1,-1),self.part(x,'source')[:,8:11,None]),-1)
        weights=self.weights(inv);owned=inv.sum((2,3,4))/12
        eligible=(inv*(self.levels<6)).sum((2,3,4))/12
        deficit=(inv*(self.targets-self.levels).clamp_min(0)).sum((2,3,4))/72
        saturated=inv[:,:,:,:,-1].sum((2,3))/12
        mechanism=torch.cat((self.enhance(inv,self.part(x,'event_posterior')),
            weights/400,weights.sum(-1,keepdim=True)/1000,owned,eligible,deficit,saturated,
            (self.part(x,'wallet')[:,:1]<0).float()),-1)
        source=self.part(x,'source');node=(self.part(x,'position')[:,0]*46).round().long()
        global_=torch.cat((self.part(x,'event_posterior'),self.part(x,'coin_posterior').reshape(n,24,2).sum(-1),
            self.part(x,'phase'),self.part(x,'position'),self.part(x,'return_phase'),self.part(x,'wallet'),
            self.part(x,'new_history'),source[:,:7],source[:,11:15],self.part(x,'seen_events'),
            self.part(x,'event_id'),self.part(x,'event_options'),self.part(x,'event_history')[:,:1],
            self.part(x,'objective'),self.part(x,'affordability'),
            self.route_table[node.clamp(0,len(self.route_table)-1)],mechanism),-1)
        return roles,global_,inv

    def actions(self,x,roles,inventory,action_to_root):
        n=len(x);device=x.device;idx=torch.arange(n,device=device)
        kind=self.part(x,'action_kind');numbers=self.part(x,'action_numbers');card=self.part(x,'selected_offer')
        select=kind[:,KINDS.index('SELECT')]>0;new=(card[:,1]>0)&select
        selected=card[:,2:5].argmax(-1);quality=card[:,5:7].argmax(-1)
        target=card[:,7:14].argmax(-1);old=card[:,14:21].argmax(-1);level=card[:,21:28].argmax(-1)
        before=roles[action_to_root,selected]
        inv=(roles[action_to_root,:,:84].reshape(n,3,2,7,6)*9 if inventory is None else inventory[action_to_root])
        role_inv=before[:,:84].reshape(n,2,7,6)
        add=F.one_hot((quality*42+target*6+(level-1).clamp_min(0)),84).to(x.dtype)*select[:,None]/9
        remove=F.one_hot((quality*42+target*6+(old-1).clamp_min(0)),84).to(x.dtype)*(select&~new)[:,None]/9
        delta=add-remove;post_role_inv=role_inv+delta.reshape(n,2,7,6)
        post_inv=inv+F.one_hot(selected,3).to(x.dtype)[:,:,None,None,None]*delta.reshape(n,1,2,7,6)*9
        pools=before[:,84:108].reshape(n,12,2).clone()
        offset=quality*3;pool_count=(pools[:,:,1]*torch.where(torch.arange(12,device=device)[None,:]<3,
            (quality==0)[:,None],(quality==1)[:,None])).sum(-1).round().long()
        remove_index=offset+(card[:,28]*9).round().long()-1
        last_index=(offset+pool_count-1).clamp(0,11)
        replacement=pools[idx,last_index].clone()
        safe_remove=remove_index.clamp(0,11)
        pools[idx,safe_remove]=torch.where(new[:,None],replacement,pools[idx,safe_remove])
        pools[idx,last_index]=torch.where(new[:,None],torch.zeros_like(replacement),pools[idx,last_index])
        counts=post_role_inv*9;target_axis=self.targets.reshape(1,1,7,1);level_axis=self.levels.reshape(1,1,1,6)
        summary=torch.stack((counts.sum((2,3)),(counts*level_axis).sum((2,3)),
            (counts*torch.minimum(target_axis,level_axis)).sum((2,3)),
            (counts*(target_axis-level_axis).clamp_min(0)).sum((2,3)),
            (counts*(target_axis>level_axis)).sum((2,3))),-1)
        psum=torch.stack((pools[:,:3,0].sum(-1)*6,pools[:,3:,0].sum(-1)*6),-1)
        pcount=torch.stack((pools[:,:3,1].sum(-1),pools[:,3:,1].sum(-1)),-1)
        summary=torch.cat((summary,psum[:,:,None],pcount[:,:,None],(psum/pcount.clamp_min(1))[:,:,None]),-1)/self.summary_scale
        after=torch.cat((post_role_inv.flatten(1),pools.flatten(1),before[:,108:122],summary.flatten(1),
            before[:,138:139],torch.zeros((n,1),device=device)),-1)*select[:,None]
        semantic=torch.cat((kind,numbers.index_select(1,self.semantic_number_columns),card[:,:28],card[:,29:],
            self.part(x,'action_option'),self.part(x,'event_expectation')),-1)
        derived=self.resources(x,post_inv,select,new,selected,quality,old,level)
        source=self.part(x,'source');position=self.part(x,'position');ret=self.part(x,'return_phase')
        node_end=(position[:,0]*46).round()>len(sim.ROUTE)
        terminal=(select&((source[:,13]>0)|((source[:,11]>0)&node_end)))
        terminal=terminal|((kind[:,KINDS.index('LEAVE')]>0)&((ret[:,2]>0)|((ret[:,0]>0)&node_end)))
        terminal=terminal|((kind[:,KINDS.index('ADVANCE')]>0)&node_end)
        return semantic,after,derived,selected,select,numbers[:,5]*6,terminal

    def resources(self,x,post_inv,select,new,selected,quality,old,level):
        n=len(x);device=x.device;kind=self.part(x,'action_kind');numbers=self.part(x,'action_numbers')
        wallet=self.part(x,'wallet');coins=wallet[:,0]*2000
        buy=kind[:,KINDS.index('BUY')]>0;enhance=kind[:,KINDS.index('ENHANCE')]>0
        restock=kind[:,KINDS.index('RESTOCK')]>0;leave=kind[:,KINDS.index('LEAVE')]>0
        paid=(wallet[:,3]*6).round().long();free=wallet[:,2]>0;rest=(wallet[:,10]*2).round()
        paid=torch.where(enhance&~free,(paid+1).clamp_max(6),paid);free=free&~enhance
        stock=(wallet[:,4:10]*8).round()
        slot=((numbers[:,3]*2).round().long()-1)*3+(numbers[:,2]*9).round().long()-1
        stock=stock-F.one_hot(slot.clamp(0,5),6)*buy[:,None];stock=stock*(~restock)[:,None];rest=rest-restock.float()
        prices=self.drink_prices.expand(n,-1)
        masked=torch.where(stock>0,prices,torch.inf)
        cheapest=masked.min(-1).values;choice=masked.argmin(-1)
        second=torch.where((stock-F.one_hot(choice,6))>0,prices,torch.inf).min(-1).values
        eligible=(post_inv[:,:,:,:,:5].sum((1,2,3,4))>0)
        cost=torch.where(free,0.,self.prices[paid]);nextcost=self.prices[torch.where(free,paid,(paid+1).clamp_max(6))]
        cost=torch.where(eligible,cost,torch.inf)
        bills=torch.stack((cost,masked[:,:3].min(-1).values,masked[:,3:].min(-1).values,
            torch.where(rest>0,100.,torch.inf)),1)
        combos=torch.stack((cost+cheapest,cheapest+second,cost+nextcost),1)
        source=self.part(x,'source');phase=self.part(x,'phase')
        in_shop=((phase[:,PHASES.index('SHOP')]>0)|(source[:,12]>0))&~leave
        bills=torch.where(in_shop[:,None],bills,torch.inf);combos=torch.where(in_shop[:,None],combos,torch.inf)
        event=(kind[:,KINDS.index('EVENT_OPTION')]+kind[:,KINDS.index('SKIP_EVENT')])>0
        oid=self.part(x,'action_option').argmax(-1)
        probability=self.event_probability[oid];deltas=self.event_delta[oid]
        one=F.one_hot(torch.zeros(n,dtype=torch.long,device=device),probability.shape[1]).float()
        probability=torch.where(event[:,None],probability,one)
        wallets=torch.where(event[:,None],coins[:,None]+deltas,numbers[:,1:2]*2000)
        threshold=torch.stack(((wallets[:,:,None]>=self.thresholds).float(),
            ((wallets[:,:,None]-self.thresholds)/500).clamp(-3,3)),-1)
        threshold=(probability[:,:,None,None]*threshold).sum(1).flatten(1)
        valid=torch.isfinite(bills);cv=torch.isfinite(combos)
        ledger_b=torch.stack((valid[:,None,:].expand(-1,probability.shape[1],-1).float(),
            (wallets[:,:,None]>=bills[:,None,:]).float(),
            ((wallets[:,:,None]-bills[:,None,:])/500).clamp(-3,3)*valid[:,None,:]),-1)
        ledger_c=torch.stack(((wallets[:,:,None]>=combos[:,None,:]).float(),
            ((wallets[:,:,None]-combos[:,None,:])/500).clamp(-3,3)*cv[:,None,:]),-1)
        ledger=torch.cat(((probability[:,:,None,None]*ledger_b).sum(1).flatten(1),
            (probability[:,:,None,None]*ledger_c).sum(1).flatten(1),paid[:,None]/6,free[:,None].float()),-1)
        history=self.part(x,'new_history');h=history[:,2]*10+(new&(level==3)).float()
        p=history[:,0];q=history[:,1]*(h<10)
        owned=post_inv.sum((2,3,4));weights=self.weights(post_inv)
        idx=torch.arange(n,device=device);own=post_inv[idx,selected]
        eligible_count=own[:,:,:,:5].sum((1,2,3));rcount=own[:,0,:,:5].sum((1,2));ccount=own[:,1,:,:5].sum((1,2))
        count=owned[idx,selected];cutoff=torch.where(selected==0,6,5)
        quota=torch.where(count<=1,0.,torch.where(count<=3,.5,torch.where(count<cutoff,.75,1.)))
        local=torch.stack((new.float(),count/12,eligible_count/12,rcount/3,ccount/9,
            ((old<6)&(level==6)).float()),-1)*select[:,None]
        local=torch.cat((local,h[:,None]/10,p[:,None],q[:,None],
            (weights[idx,selected]/400*select)[:,None],weights.sum(-1,keepdim=True)/1000,
            (quota*select)[:,None]),-1)
        return torch.cat((threshold,ledger,local,self.enhance(post_inv,self.part(x,'event_posterior'))),-1)


def encode_structured_roots(module,roots,*,amp=False):
    roles,global_,inventory=module.projector.roots(roots)
    return encode_root_features(module,roles,global_,inventory,amp=amp)


def encode_root_features(module,roles,global_,inventory=None,*,amp=False,return_calibration_offset=False):
    """Optionally return an offset with gradients confined to the offset head."""
    def linear(name,value):return value@module.weights[name+'_W']+module.weights[name+'_b']
    with torch.autocast(device_type=roles.device.type,dtype=torch.bfloat16,enabled=bool(amp and roles.device.type=='cuda')):
        role=F.silu(linear('role_0',roles));role=F.silu(linear('role_1',role));tokens=torch.cat((roles,role),-1)
        ge=F.silu(linear('global_0',global_));ge=F.silu(linear('global_1',ge))
        context=torch.cat((global_,ge,tokens.flatten(1)),-1)
        context=F.silu(linear('context_0',context));context=F.silu(linear('context_1',context))
        norm=context*torch.rsqrt(context.square().mean(-1,keepdim=True)+1e-6)*module.weights['residual_gamma']
        context=context+linear('residual_0_1',F.silu(linear('residual_0_0',norm)))/math.sqrt(2)
        packet=torch.cat((context,global_,roles.flatten(1)),-1)
        projection=linear('root_projection',packet)
        offset_hidden=F.silu(linear('offset_0',packet))
        if return_calibration_offset:
            calibration_hidden=F.silu(linear('offset_0',packet.detach()))
    with torch.autocast(device_type=roles.device.type,enabled=False):
        offset=linear('offset_1',offset_hidden.float()).squeeze(-1)
        if return_calibration_offset:
            calibration_offset=linear('offset_1',calibration_hidden.float()).squeeze(-1)
    encoded=roles,inventory,tokens,projection,offset
    return (encoded,calibration_offset) if return_calibration_offset else encoded


def score_structured_actions(module,flat,encoded,action_to_root,*,amp=False):
    roles,inventory,tokens,projection,offset=encoded
    semantic,after,derived,selected,select,reward,terminal=module.projector.actions(flat,roles,inventory,action_to_root)
    return score_action_features(module,encoded,action_to_root,semantic,after,derived,selected,select,reward,terminal,amp=amp)


def score_action_features(module,encoded,action_to_root,semantic,after,derived,selected,select,reward,terminal,
                          *,amp=False,return_action_hidden=False):
    roles,inventory,tokens,projection,offset=encoded
    def linear(name,value):return value@module.weights[name+'_W']+module.weights[name+'_b']
    with torch.autocast(device_type=semantic.device.type,dtype=torch.bfloat16,enabled=bool(amp and semantic.device.type=='cuda')):
        own=tokens[action_to_root,selected]*select[:,None]
        packet=torch.cat((semantic,own,after,derived),-1)
        h=F.silu(projection[action_to_root]+linear('action_projection',packet))
        h=F.silu(linear('action_0',h));h=F.silu(linear('action_1',h))
    with torch.autocast(device_type=semantic.device.type,enabled=False):
        residual=linear('action_2',h.float()).squeeze(-1)
        q=reward/20+(~terminal).float()*(offset[action_to_root]+residual)
    return (q,h) if return_action_hidden else q


def structured_forward(module,x,*,root_rows=None,action_to_root=None,amp=False):
    """Normalized Q; 3-D padded roots and explicit ragged groups share encoders."""
    if x.ndim==3:
        roots=x[:,0];count=x.shape[1];flat=x.flatten(0,1)
        action_to_root=torch.arange(len(x),device=x.device).repeat_interleave(count)
    else:
        flat=x
        if root_rows is None:
            roots=x;action_to_root=torch.arange(len(x),device=x.device)
        else:roots=x.index_select(0,root_rows)
    if flat.shape[-1]==PACKED_PUBLIC_DIM:
        roles=roots[:,:420].reshape(-1,3,140);global_=roots[:,420:730]
        encoded=encode_root_features(module,roles,global_,amp=amp)
        return score_action_features(module,encoded,action_to_root,flat[:,730:876],flat[:,876:1016],
            flat[:,1016:1088],flat[:,1088].long(),flat[:,1089]>0,flat[:,1090],flat[:,1091]>0,amp=amp)
    encoded=encode_structured_roots(module,roots,amp=amp)
    return score_structured_actions(module,flat,encoded,action_to_root,amp=amp)


@torch.no_grad()
def prepack_structured_corpus(data,chunk_roots=256):
    """Compute immutable public action mechanics once per corpus, outside fit.

    Only learned role/context tensors are recomputed after every weight update.
    Existing resident/pinned minibatch code remains unchanged, and its measured
    memory budget includes the new public packet before placement on CUDA.
    """
    source=data.x
    projector=PublicProjector().to(source.device)
    count,width,_=source.shape
    packed=source.new_empty((count,width,PACKED_PUBLIC_DIM))
    for start in range(0,count,chunk_roots):
        x=source[start:start+chunk_roots];n=len(x)
        roots=x[:,0];flat=x.flatten(0,1)
        roles,global_,inventory=projector.roots(roots)
        groups=torch.arange(n,device=x.device).repeat_interleave(width)
        semantic,after,derived,selected,select,reward,terminal=projector.actions(flat,roles,inventory,groups)
        common=torch.cat((roles.flatten(1),global_),-1)
        local=torch.cat((semantic,after,derived,selected[:,None].float(),select[:,None].float(),
            reward[:,None],terminal[:,None].float()),-1).reshape(n,width,-1)
        packed[start:start+n,:,:730]=common[:,None,:]
        packed[start:start+n,:,730:]=local
    data.x=packed
    data.bytes+=packed.numel()*packed.element_size()-source.numel()*source.element_size()
    data.structured_public_prepacked=True
    return data


@torch.inference_mode()
def encode_roots_bounded(model,features,root_rows,chunk_rows,*,public_projector=None):
    """Bound trunk activations as well as action activations during rollouts.

    Retain only tokens/projection/offset (6,292 bytes per FP32 root). The raw
    roles are a view into tokens; per-action inventory is reconstructed from
    that public view. Chunk outputs fill the cache directly, without a cat
    that briefly doubles the retained root packet.
    """
    count=len(root_rows);device=features.device
    tokens=torch.empty((count,3,396),device=device,dtype=torch.float32)
    projection=torch.empty((count,384),device=device,dtype=torch.float32)
    offset=torch.empty(count,device=device,dtype=torch.float32)
    for start in range(0,count,chunk_rows):
        end=min(count,start+chunk_rows)
        local=(model.encode_roots(features.index_select(0,root_rows[start:end])) if public_projector is None
               else public_projector.encode_roots(model,features,root_rows[start:end]))
        tokens[start:end].copy_(local[2]);projection[start:end].copy_(local[3]);offset[start:end].copy_(local[4])
        del local
    return tokens[:,:,:140],None,tokens,projection,offset
