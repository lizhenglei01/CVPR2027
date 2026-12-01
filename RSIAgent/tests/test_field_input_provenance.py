from mam.field_input_provenance import literal_dom_maps, recover_static_dom_attempts


def test_linked_literal_dom_map_is_an_attempt_not_a_confirmed_write():
    code='''script="""(()=>{let vals={'amount':'1000','currency':'USD'};
    for(let[id,val]of Object.entries(vals)){let e=document.getElementById(id);e.value=val;}})()"""'''
    rows,gaps=literal_dom_maps(code)
    assert len(rows)==2 and not gaps
    assert all(not r['particular_assignment_executed'] for r in rows)


def test_bulk_submission_and_printed_values_are_not_input_proof():
    rows,_=literal_dom_maps("payload={'amount':'1000','calculatedTotal':'7800'}\nrequests.post(url,json=payload)")
    assert not rows


def test_dynamic_map_is_reported_as_unresolved_not_silently_invented():
    rows,gaps=literal_dom_maps('''expr="""for(let[id,val]of Object.entries(VALS)){let e=document.getElementById(id);e.value=val;}"""''')
    assert not rows and gaps


def test_literal_quotes_do_not_execute_code():
    rows,_=literal_dom_maps('''script="""let vals={'amount':__import__('os').system('no')};for(let[id,val]of Object.entries(vals)){document.getElementById(id).value=val;}"""''')
    assert not rows


def test_static_loop_substitution_extracts_separate_expense_inputs():
    code = '''
receipts = [{'amount':'500'}, {'amount':'811.90'}]
for idx, vals in enumerate(receipts):
    expr = "for(let[id,val]of Object.entries(VALS)){let e=document.getElementById(id);e.value=val;}".replace('VALS',json.dumps(vals))
    print(ev(s,expr))
'''
    batches = recover_static_dom_attempts(code)
    assert [b['inputs'][0]['attempted_value'] for b in batches] == ['500', '811.90']
    assert all(not b['inputs'][0]['particular_assignment_executed'] for b in batches)


def test_static_date_corrections_are_extracted_without_running_history():
    code = '''
for line,date in [(1,'12-Nov-2025'),(2,'02-Dec-2025')]:
    print(ev(s,"let e=document.getElementById('receipt-date');e.value="+json.dumps(date)+";"))
'''
    batches = recover_static_dom_attempts(code)
    assert [b['inputs'][0]['attempted_value'] for b in batches] == ['12-Nov-2025', '02-Dec-2025']


def test_dynamic_or_unexecuted_function_body_is_not_expanded():
    code = '''
def unused():
    ev(s,"let e=document.getElementById('amount');e.value=1000;")
ev(s,load_external_script())
'''
    assert recover_static_dom_attempts(code) == []
