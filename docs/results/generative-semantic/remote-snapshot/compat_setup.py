from pathlib import Path
import hashlib,zipfile,subprocess,sys,json
P=Path('/kaggle/working/clip-rank/generative-semantic-diagnosis')
assert Path('/kaggle/working').is_dir()
archive=P/'compat.zip'
with archive.open('wb') as out:
    for i in range(19):out.write((P/('compat-'+str(i).zfill(3)+'.part')).read_bytes())
assert archive.stat().st_size==14809214
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='868934a41ee35d82a3adeb936b39afc25251796493b21e10cee5f753ddf5b10e'
model=P/'model';model.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:z.extractall(model)
(model/'__init__.py').write_text('')
vendor=P/'vendor'
wheels=list((model/'wheels').glob('*.whl'))
assert len(wheels)==4,[p.name for p in wheels]
command=[sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(vendor),*[str(p) for p in wheels]]
result=subprocess.run(command,text=True,capture_output=True,timeout=120)
(P/'dependency-install.log').write_text(result.stdout+result.stderr)
assert result.returncode==0,result.stderr
probe="from caption import *\nimport transformers,tokenizers\nprint('VERSIONS',transformers.__version__,tokenizers.__version__)\nconfig=Florence2Config.from_pretrained(str(M),local_files_only=True)\nprocessor=Florence2Processor(CLIPImageProcessor.from_pretrained(str(M),local_files_only=True),BartTokenizerFast.from_pretrained(str(M),local_files_only=True))\nx=processor(text=['<CAPTION>'],images=[Image.new('RGB',(224,224),'white')],return_tensors='pt',padding=True)\nprint('PROCESSOR', {k:list(v.shape) for k,v in x.items()})\nprint('CLASS',Florence2ForConditionalGeneration.__name__)\n"
test=subprocess.run([sys.executable,'-c',probe],cwd=P,text=True,capture_output=True,timeout=120)
(P/'compatibility.log').write_text(test.stdout+test.stderr)
print(test.stdout);print(test.stderr[-2500:])
assert test.returncode==0
(P/'compatibility.json').write_text(json.dumps(dict(imports=True,processor=True,package_versions=dict(transformers='4.51.3',tokenizers='0.21.4'),network=False,training=False)))
