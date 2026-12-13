"""Algebraic and identification checks, independent of the simulation bank."""
import json
import numpy as np
from published_pfe import evaluate_pfe, visible_features, solve_difference_ols, RELATIVE_CUTOFF


def main():
    rng = np.random.default_rng(2026120402)
    E = rng.normal(size=(18, 2, 9)); y = rng.normal(size=(18, 2, 3))
    off = rng.integers(0, 2, 18); cs = np.repeat(np.arange(0, 18, 3), 3)
    result = evaluate_pfe(E, y, off, cs)
    z = visible_features(E, cs)
    D = (np.arange(2)[None, :] == off[:, None]).reshape(-1)
    pair_dummies = np.repeat(np.eye(18), 2, axis=0)
    full = np.column_stack([D, z.reshape(36, 9), pair_dummies])
    endpoint_coefficient = np.linalg.lstsq(full, y.reshape(36, 3), rcond=RELATIVE_CUTOFF)[0][0]
    np.testing.assert_allclose(endpoint_coefficient, result['estimate'], atol=1e-11)
    np.testing.assert_allclose(result['pair_contrasts'].mean(0), result['estimate'], atol=1e-11)
    for ids in [np.array([3]), np.arange(18)]:
        e1,y1,o1=E.copy(),y.copy(),off.copy();e1[ids]=e1[ids,::-1];y1[ids]=y1[ids,::-1];o1[ids]=1-o1[ids]
        np.testing.assert_allclose(evaluate_pfe(e1,y1,o1,cs)['estimate'],result['estimate'],atol=1e-11)
    # Rank-deficient nuisance slopes do not necessarily confound the intercept.
    x=rng.normal(size=(18,2)); xr=np.column_stack([x,x[:,0],np.zeros(18)])
    identified=solve_difference_ols(xr,rng.normal(size=18))
    assert identified['identified'] and identified['rank']==3
    zero=solve_difference_ols(np.zeros((18,9)),np.arange(18.))
    assert zero['identified']
    np.testing.assert_allclose(zero['estimate'],np.mean(np.arange(18.)),atol=1e-12)
    # A covariate equal to one aliases the treatment/intercept: do not report it.
    bad=solve_difference_ols(np.ones((18,1)),rng.normal(size=18))
    assert not bad['identified'] and np.isnan(bad['estimate'])
    # Exact linear model and pair intercepts recover the treatment coefficient.
    tau=np.array([.7,-1.2,2.]);beta=rng.normal(size=(9,3));alpha=rng.normal(size=(18,1,3))
    ym=alpha+z@beta+D.reshape(18,2,1)*tau
    np.testing.assert_allclose(evaluate_pfe(E,ym,off,cs)['estimate'],tau,atol=1e-11)
    print(json.dumps(dict(pair_fixed_effect_equivalence='passed',endpoint_exchange='passed',
        rank_deficient_identified_intercept='passed',unidentified_intercept='passed',
        exact_linear_treatment='passed',zero_features='passed'),indent=2))


if __name__=='__main__':main()
