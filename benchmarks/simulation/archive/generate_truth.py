"""Replay the original cohort with RK4; internal times are never fitted observations."""
from pathlib import Path
import importlib.util, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    spec = importlib.util.spec_from_file_location('generator', ROOT/'inputs/grn_generator.py')
    gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    with np.load(ROOT/'inputs/TRUTH.npz') as z:
        original = {k:z[k].copy() for k in z.files}
    def field(x,t):
        f=gen.rhs(x,t/2,'branch3')/2; f[...,2:]*=2
        return f
    x=original['expression'][0].copy(); saved=[x.copy()]
    for step in range(2000):
        t=step*.01
        k1=field(x,t); k2=field(x+.005*k1,t+.005)
        k3=field(x+.005*k2,t+.005); k4=field(x+.01*k3,t+.01)
        x+=.01*(k1+2*k2+2*k3+k4)/6
        assert np.isfinite(x).all() and (x>=0).all()
        if (step+1)%25==0: saved.append(x.copy())
    latent=np.asarray(saved); times=np.arange(81)/4
    np.testing.assert_allclose(latent[::4],original['expression'],rtol=0,atol=1e-12)
    internal=np.flatnonzero(np.arange(81)%4)
    # Fixed before scoring. Only newly evaluated times receive fresh noise.
    measured=latent.copy()
    measured[internal]*=np.exp(np.random.default_rng(2026110301).normal(0,.15,(60,1000,4))-.15**2/2)
    measured[::4]=original['measured']
    transform=lambda a:(np.log1p(a)-original['pca_mean'])@original['pca_components'].T/original['coordinate_scale']
    np.testing.assert_allclose(transform(measured[::4]),original['position'],rtol=1e-12,atol=1e-12)
    velocities=np.asarray([field(a,t) for a,t in zip(latent,times)])
    clean=(velocities/(1+latent))@original['pca_components'].T/original['coordinate_scale']
    out=ROOT/'source_data';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'QUARTER_TIME_TRUTH.npz',time=times,expression=latent,measured=measured,
        latent_position=transform(latent),measured_position=transform(measured),clean_velocity=clean,
        label=gen.labels(latent,original['reference']),reference=original['reference'],
        pca_mean=original['pca_mean'],pca_components=original['pca_components'],coordinate_scale=original['coordinate_scale'])
    (out/'TRUTH_REPLAY_AUDIT.json').write_text(json.dumps(dict(
        replay_integer_snapshots_max_error=float(np.max(np.abs(latent[::4]-original['expression']))),
        internal_times=times[internal].tolist(),measurement_noise_seed=2026110301,
        rk4_step=.01,particles=1000,independent_cohorts=1,
        new_times_used_for_fit=False,new_times_used_for_PCA=False),indent=2))
    print('Truth replay passed: 21 original times + 60 internal times.',flush=True)

if __name__=='__main__': main()
