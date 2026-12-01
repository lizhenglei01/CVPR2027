"""Read-only offline UI reconstruction from archived ExpenseFlow state.

These are new screenshots of reconstructed states, not historical screenshots.
The web resources are unchanged copies of ExpenseFlow. Network requests are
limited to this process's loopback server; API writes are intercepted in memory.
"""
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
import argparse
import json
import hashlib
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'OnlineMAM_Method_Figures/Offline_Replay_Captures/t008'
SITE=OUT/'site'
SOURCE=BASE/'RSIAgent/runtime_runs/t008_actor_category_repair_20261031'


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=str(SITE)))
    Thread(target=server.serve_forever,daemon=True).start()
    origin=f'http://127.0.0.1:{server.server_port}'
    results=[];requests_log=[];errors=[]
    before=json.loads((SOURCE/'restored_workspace_before_actor.json').read_text())
    after=json.loads((SOURCE/'final_submission_readback.json').read_text())
    report_id=before['submitted_expense_reports'][0]['reportNumber']
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,
            args=['--no-sandbox','--disable-dev-shm-usage','--disable-background-networking'])
        for label,state in [('before',before),('after',after)]:
            context=browser.new_context(viewport={'width':1920,'height':1080},device_scale_factor=1)
            def route(request_route):
                req=request_route.request;url=urlparse(req.url)
                if url.hostname not in ['127.0.0.1','localhost']:
                    requests_log.append({'state':label,'path':url.path,'method':req.method,'action':'blocked_external'})
                    request_route.abort();return
                if url.path.startswith('/api/'):
                    requests_log.append({'state':label,'path':url.path,'method':req.method,'action':'fulfilled_in_memory'})
                    value=state if url.path.endswith('/workspace') else {'ok':True}
                    request_route.fulfill(status=200,content_type='application/json',body=json.dumps(value));return
                request_route.continue_()
            context.route('**/*',route)
            storage=state['local_storage']
            init='''(snapshot => {
                if (sessionStorage.getItem('offlineReplayInitialized')) return;
                localStorage.clear();
                for (const [key,value] of Object.entries(snapshot))
                    localStorage.setItem(key, typeof value === 'string' ? value : JSON.stringify(value));
                sessionStorage.setItem('offlineReplayInitialized','1');
            })(%s);'''%json.dumps(storage)
            context.add_init_script(init)
            page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
            page.goto(origin+'/expenseflow/submitted-report.html?report='+report_id,wait_until='networkidle')
            page.wait_for_timeout(300)
            body=page.inner_text('body')
            assert report_id in body
            required='Travelling - Airfare (Basic Economy Class)' if label=='before' else 'Conference - Airfare (Basic Economy Class)'
            assert required in body
            path=OUT/f'T008_{label}_submitted_report_REPLAY.png'
            page.screenshot(path=str(path),full_page=True)
            results.append({'file':str(path),'state':label,'view':'submitted-report','source':str(SOURCE/('restored_workspace_before_actor.json' if label=='before' else 'final_submission_readback.json'))})
            if label in ('before','after'):
                report=state['submitted_expense_reports'][0]
                # Map saved report fields to the original application's editable
                # local draft schema; no business-field values are invented.
                draft={'expenseHeader':report['header'],'expenseHeaderDraft':report['header'],
                       'expenseLines':report['lines'],'expenseLinesDraft':report['lines'],
                       'perDiemLines':report['perDiemLines'],'perDiemLinesDraft':report['perDiemLines'],
                       'expenseAllocations':report['allocations'],'expenseTargetLine':'3','perDiemTargetLine':'2'}
                page.evaluate('data=>{for(const[k,v]of Object.entries(data))localStorage.setItem(k,typeof v==="string"?v:JSON.stringify(v));}',draft)
                page.goto(origin+'/expenseflow/expense-line-details.html?line=3',wait_until='networkidle')
                page.wait_for_timeout(200)
                if args.probe:
                    print('EDITOR BODY',page.inner_text('body')[:5000])
                    print('SELECTS',page.locator('select').evaluate_all('(els)=>els.map(e=>({id:e.id,name:e.name,value:e.value,options:Array.from(e.options).map(o=>o.textContent)}))'))
                for view,url,selector,expected in [
                    ('airfare','expense-line-details.html?line=3','#detail-expense-type',report['lines']['3']['expenseType']),
                    ('subsistence','per-diem-details.html?line=2','#per-diem-expense-type',report['perDiemLines']['2']['expenseType']),
                ]:
                    page.goto(origin+'/expenseflow/'+url,wait_until='networkidle')
                    page.wait_for_timeout(200)
                    actual=page.locator(selector).input_value()
                    assert actual==expected,(label,view,actual,expected)
                    for detail in (False,True):
                        suffix='_DETAIL' if detail else ''
                        path=OUT/f'T008_{view}_editor_{label}{suffix}_REPLAY.png'
                        if detail:
                            page.screenshot(path=str(path),clip={'x':0,'y':0,'width':1180,'height':640 if view=='subsistence' else 420})
                        else:
                            page.screenshot(path=str(path),full_page=True)
                        results.append({'file':str(path),'state':label,'view':view+'-editor',
                            'source':str(SOURCE/('restored_workspace_before_actor.json' if label=='before' else 'final_submission_readback.json')),
                            'draft_mapping':'saved report mapped to original draft schema',
                            'historical_navigation_reconstructed':True,'field_value':actual,'detail_view':detail})
            context.close()
        browser.close()
    server.shutdown()
    for row in results:row['sha256']=hashlib.sha256(Path(row['file']).read_bytes()).hexdigest()
    audit={'type':'offline_state_reconstruction','historical_screenshots':False,'captures':results,
           'network_requests':requests_log,'browser_errors':errors,'original_site_writes':0,
           'actor_calls':0,'model_calls':0,'evaluator_calls':0,
           'frontend':'Unchanged copied application resources; fetched 2026-11-09; exact historical frontend version not independently proven.'}
    (OUT/'REPLAY_MANIFEST.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print('CAPTURES',len(results),'ERRORS',errors)


if __name__=='__main__':main()
