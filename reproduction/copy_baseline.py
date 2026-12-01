"""Copy current source trees without changing their working files or Git history."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

DEST = Path(__file__).resolve().parents[1]
SOURCE = DEST.parent
AUDIT = DEST / 'reproduction'
COMMON = ['.git', '__pycache__', '*.pyc', '.pytest_cache', '.mypy_cache', '.ruff_cache',
          '.venv', '.venv-*', '.env', '.envrc', '.owq-*', 'node_modules', '*.qcow2',
          '*.vmdk', '*.iso', '*.zip', '*.tar.gz']
EXTRA = {
 'RSIAgent': ['/results/', '/runtime_runs/', '/runtime_actor_workspaces/',
              '/pytest-of-*/', '/paper_figures/'],
 'OSWorld-V2': ['/docker_vm_data', '/cache/', '/results/', '/runs/', '/logs/',
                '/tmp/', '/workspace/', '/dsh_home/', '/third_party/',
                '/.agentdebug/', '/.agents/', '/.claude/', '/.codex/',
                '/OSWorld2.0.pdf', '/osworld.egg-info/'],
 'OSWorld-V1': ['/docker_vm_data/', '/runtime_runs/', '/logs/', '/.cache/'],
}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024), b''):h.update(b)
 return h.hexdigest()

def main():
 AUDIT.mkdir(exist_ok=True)
 report={'created_utc':datetime.now(timezone.utc).isoformat(),
         'source_root':str(SOURCE),'destination_root':str(DEST),
         'snapshot_kind':'current working tree, including modified and untracked source',
         'new_method_implemented':False,'source_files_modified':False,'trees':{},'files':[]}
 for name,patterns in EXTRA.items():
  src=SOURCE/name;dst=DEST/name
  if dst.exists():raise RuntimeError(f'Refuse to overwrite an existing destination: {dst}')
  cmd=['rsync','-a','--safe-links']
  for pat in COMMON+patterns:cmd+=['--exclude',pat]
  cmd += [str(src)+'/',str(dst)+'/']
  subprocess.run(cmd,check=True,capture_output=True,text=True)
  head=subprocess.run(['git','-C',str(src),'rev-parse','HEAD'],capture_output=True,text=True)
  status=subprocess.run(['git','-C',str(src),'status','--short','--untracked-files=all'],capture_output=True,text=True)
  (AUDIT/(name+'_source_git_status.txt')).write_text(status.stdout)
  total=0;count=0;symlinks=[]
  for p in sorted(dst.rglob('*')):
   rel=p.relative_to(dst);original=src/rel
   if p.is_symlink():symlinks.append({'path':str(rel),'target':os.readlink(p)});continue
   if not p.is_file():continue
   digest=sha(p)
   if digest!=sha(original):raise RuntimeError('Copy verification failed: '+str(rel))
   if p.stat().st_ino==original.stat().st_ino and p.stat().st_dev==original.stat().st_dev:
    raise RuntimeError('A writable source file was hard-linked: '+str(rel))
   total+=p.stat().st_size;count+=1
   report['files'].append({'tree':name,'path':str(rel),'bytes':p.stat().st_size,'sha256':digest})
  report['trees'][name]={'source_head':head.stdout.strip(),'copied_files':count,
                       'copied_bytes':total,'exclude_patterns':COMMON+patterns,
                       'symlinks':symlinks}
 (AUDIT/'SOURCE_COPY_MANIFEST.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 print(json.dumps({k:{x:v for x,v in value.items() if x not in ['exclude_patterns','symlinks']} for k,value in report['trees'].items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
