"""Audit-only potential-outcome algebra. Never imported by estimator.py."""
import numpy as np
from estimator import pair_weights

def coefficients(q,contexts,W,fixed_difference=None):
    s=q.mean(axis=-1);tau=q[...,0]-q[...,1]
    weight=pair_weights(contexts)
    a=s[:,0]-s[:,1]-np.einsum('ije,je->i',W,s)
    if fixed_difference is not None:a-=fixed_difference
    b=np.sum(W*(tau*np.array([1.,-1.])/2)[None,:,:],axis=-1)
    r=weight*a
    cross=-(weight[:,None]*b+weight[None,:]*b.T)
    upper=np.triu(cross,1)
    center=float(weight@tau.mean(axis=-1))
    return dict(center=center,linear=r,quadratic=upper,
                assignment_variance=float(r@r+np.sum(upper**2)),
                linear_variance=float(r@r),quadratic_variance=float(np.sum(upper**2)))

def assigned(q,signs):
    s=q.mean(axis=-1);tau=q[...,0]-q[...,1]
    return s+signs[...,None]*np.array([1.,-1.])*tau/2

def evaluate_polynomial(coef,signs):
    return coef['center']+signs@coef['linear']+np.einsum('bi,ij,bj->b',signs,coef['quadratic'],signs)
