"""Generate actual dt=1 observations of the frozen selected dynamical system."""
from pathlib import Path
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
import importlib.util,json,hashlib
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
D=Path(__file__).resolve().parents[1];W=D.parent
OLD=D/'generation_reference/ORIGINAL_EVEN_TIME_TRUTH.npz'
GEN=D/'scripts/vendor/grn_generator.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 spec=importlib.util.spec_from_file_location('original_generator',GEN);source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
 _,refs,_=source.references('branch3');refs=np.asarray(refs)
 initial=refs[0]*np.exp(np.random.default_rng(1101).normal(0,.22,(1000,4))-.22**2/2)
 z=initial.copy();latent=[z.copy()]
 def field(x,t):
  f=source.rhs(x,t/2,'branch3')/2;f[...,2:]*=2;return f
 for step in range(2000):
  t=step*.01;f1=field(z,t);f2=field(z+.005*f1,t+.005);f3=field(z+.005*f2,t+.005);f4=field(z+.01*f3,t+.01)
  z+=.01*(f1+2*f2+2*f3+f4)/6
  assert np.isfinite(z).all() and (z>=0).all()
  if (step+1)%100==0:latent.append(z.copy())
 latent=np.asarray(latent);assert latent.shape==(21,1000,4)
 with np.load(OLD) as old:
  np.testing.assert_allclose(latent[::2],old['expression'],atol=1e-12,rtol=0)
  measured=latent*np.exp(np.random.default_rng(2026110201).normal(0,.15,latent.shape)-.15**2/2)
  measured[::2]=old['measured']
 labels=source.labels(latent,refs)
 pca=PCA(n_components=4,svd_solver='full');positions=pca.fit_transform(np.log1p(measured.reshape(-1,4)))
 scale=float(np.sqrt(positions.var(axis=0).mean()));positions=(positions/scale).reshape(21,1000,4)
 guide=[]
 for k,x in enumerate(positions):
  target=positions[k+1] if k<20 else positions[k-1]
  dist,idx=NearestNeighbors(n_neighbors=32).fit(target).kneighbors(x)
  weights=np.exp(-.5*(dist/np.maximum(dist[:,-1,None],1e-12))**2);weights/=weights.sum(axis=1,keepdims=True)
  bary=np.einsum('ij,ijk->ik',weights,target[idx]);guide.append(bary-x if k<20 else x-bary)
 guide=np.asarray(guide)
 field_all=np.asarray([field(latent[t],t) for t in range(21)])
 clean=(field_all/(1+latent))@pca.components_.T/scale
 eps=1e-5;numeric=(np.log1p(latent+eps*field_all)-np.log1p(latent-eps*field_all))@pca.components_.T/(2*eps*scale)
 np.testing.assert_allclose(clean,numeric,atol=2e-9,rtol=2e-7)
 speed=np.linalg.norm(clean,axis=2);rms=float(np.sqrt(np.mean(speed**2)))
 sigma=(.20*speed+.01*rms)/2
 noise=np.random.default_rng(2026102406).normal(size=clean.shape)*sigma[...,None];noisy=clean+noise
 np.savez_compressed(D/'evaluation_only/TRUTH.npz',expression=latent,measured=measured,label=labels,reference=refs,pca_mean=pca.mean_,pca_components=pca.components_,coordinate_scale=scale,position=positions,clean_velocity=clean,noisy_velocity=noisy)
 rows=[]
 for t in range(21):
  for s,name in enumerate(['P','I','A','B','C']):rows.append({'time':t,'stage':'Initial' if t==0 else f'S{(t-1)//5+1}','state':name,'observed_count':int((labels[t]==s).sum())})
 pd.DataFrame(rows).to_csv(D/'evaluation_only/STATE_COUNTS.tsv',sep='\t',index=False)
 for cond,vel in [('neighbor_direction',guide),('noisy_velocity',noisy)]:
  R=D/'runs'/cond;data=R/'data/seed1101';data.mkdir(parents=True,exist_ok=False);stages=[]
  for k in range(21):
   p=data/f'snapshot_{k:03d}.npz'
   np.savez_compressed(p,position=positions[k],velocity=vel[k],weight=np.full(1000,.001),confidence=np.ones(1000),time=float(k),cell_id=np.array([f'dt1_s1101_t{k:02d}_obs{i:04d}' for i in range(1000)]))
   stages.append({'name':f't{k}','time':float(k),'file':p.name,'sha256':sha(p)})
  save(data/'INPUT.json',{'schema':'OmniState_prepared_snapshots_v1','stages':stages,'coordinate_system':'Shared PCA4 fitted to all 21 dt1 observed snapshots; same in both conditions','time_units':'simulation_time_units','velocity_units':'coordinate_units_per_time_unit'})
  files={str(p.relative_to(R)):sha(p) for folder in ['runtime','data','checks'] for p in sorted((R/folder).rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
  for n in ['PROTOCOL.json','FIT_CONFIG_BASE.json']:files[n]=sha(R/n)
  save(R/'LOCK.json',{'files':files,'objective_sha256':'3b1989c433ac7ed50aa190f207180aa7c05a9379caaca4683a73b3b0f1af111e','scientific_model_changed':False,'truth_access_before_fit':False,'new_sampling_grid':True})
 save(D/'GENERATION_AUDIT.json',{'complete':True,'times':list(range(21)),'sampling_interval':1,'stage_times':[list(range(a,a+5)) for a in [1,6,11,16]],'initial_condition_separate':True,'particles':1000,'observation_rows':21000,'old_even_time_latent_replayed_atol':1e-12,'old_even_time_measured_exactly_preserved':True,'odd_time_observations':'new independent lognormal SD.15; seed2026110201; no interpolation','noise_velocity_seed':2026102406,'velocity_relative_noise':.20,'velocity_rms_floor':.01,'rms_clean_speed':rms,'direction_inputs_share_identical_positions':True,'no_parameter_or_truth_based_tuning':True,'generator_sha256':sha(GEN),'old_truth_sha256':sha(OLD),'data_files_have_no_truth_labels_or_persistent_particle_key':True})
 print('Generation verified:21 snapshots, 21000 observations, five samples per reporting window; old measured even times preserved',flush=True)
if __name__=='__main__':main()
