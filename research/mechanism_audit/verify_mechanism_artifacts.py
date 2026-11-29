import json,hashlib,torch
from pathlib import Path
root=Path('/kaggle/working/clip-rank')
families=['contour-occupancy','register-mechanism-audit','cls-feedback-intervention','causal-noun-context','mlp-path-audit','second-order-cross-domain','domain-circuit-null','causal-response-identification','sparse-concept-inversion','semantic-hypothesis-intervention','concept-causal-dependence','hidden-moment-transfer','mlp-gate-diagnosis','circuit-null-calibration']
checks=[]
for family in families:
 for report in sorted((root/family).glob('sketchy*.json')):
  meta=json.loads(report.read_text()); tensor=report.with_suffix('.pt')
  if not tensor.exists():continue
  values=torch.load(tensor,weights_only=True)
  checked=0;error=0.
  for name,result in meta.get('conditions',meta.get('controls',meta.get('methods',{}))).items():
   key=name+'_ap'
   if key not in values:continue
   ap=values[key]
   assert ap.ndim==1 and torch.isfinite(ap).all() and (ap>=0).all() and (ap<=1.00001).all(),(family,key)
   difference=abs(100*ap.mean().item()-result['mAP'])
   assert difference<3e-5,(family,key,difference)
   checked+=1;error=max(error,difference)
  sha=hashlib.sha256(tensor.read_bytes()).hexdigest()
  if 'evidence_sha256' in meta:assert sha==meta['evidence_sha256'],report
  checks.append({'report':str(report.relative_to(root)),'verified_conditions':checked,'max_mAP_error':error,'tensor_sha256':sha})
output={'checks':checks,'verified_conditions':sum(x['verified_conditions'] for x in checks),'torch':torch.__version__,'cuda_devices':torch.cuda.device_count(),'all_checks_passed':True}
(root/'mechanism-artifact-verification.json').write_text(json.dumps(output,indent=2))
print(json.dumps(output))
