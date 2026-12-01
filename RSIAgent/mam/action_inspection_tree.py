"""Project observed structure into an action-bounded inspection tree.

Terminal actions never receive internal children. FILL uses actual records;
INSERT uses cited normative material requirements. Reference properties and
other observed fields are never promoted into acceptance requirements by being
visible. This module does not adjudicate or generate hypotheses.
"""
from __future__ import annotations

from mam.contextual_evidence_graph import _text
from mam.judgment_discovery import _discovery_refs
from mam.object_evidence_scoring import fingerprint
from mam.action_scoped_discovery import ACTION_DIMENSIONS
from mam.deliverable_object_tree import _anchor


TERMINAL_ACTIONS={'CREATE','UPLOAD','SUBMIT'}


def build_action_inspection_tree(bundle,structure,proposal):
    if structure['source_bundle_fingerprint']!=fingerprint(bundle):
        raise ValueError('Structure/source snapshot mismatch')
    inventory=structure['nodes']; contains={}
    for e in structure['edges']:
        if e['relation']=='CONTAINS':contains.setdefault(e['from'],[]).append(e['to'])
    nodes,edges,pending={},[],[]
    task=structure['task_root'];nodes[task]={'id':task,'kind':'TASK','label':bundle['task_id']}
    def add(key,**attrs):
        identity='check_'+fingerprint(key)[:22]
        if identity not in nodes:nodes[identity]={'id':identity,**attrs}
        return identity
    def connect(parent,child):
        row={'from':parent,'to':child,'relation':'CONTAINS'}
        if row not in edges:edges.append(row)
    def walk(start):
        todo=[start];seen=set()
        while todo:
            nid=todo.pop()
            if nid not in seen:
                seen.add(nid);todo.extend(contains.get(nid,[]))
        return seen
    # Repeated aliases of one physical observation contribute roles/materials to
    # one deliverable, not separate copies of its acceptance tree.
    proposals={}
    anchors={fingerprint(inventory[r]['anchor']):r for r in structure['deliverable_roots']}
    for d in proposal.get('deliverables',[]):
        try:
            a=_anchor(bundle,d['anchor']);rid=anchors.get(fingerprint(a))
            if rid:proposals.setdefault(rid,[]).append(d)
        except (ValueError,KeyError,TypeError):continue  # Already retained by the structure audit.
    for rid in structure['deliverable_roots']:
        root=inventory[rid];nodes[rid]={'id':rid,'kind':'DELIVERABLE','label':root['label'],
            'inventory_id':rid,'version_sha256':root.get('version_sha256')}
        connect(task,rid)
        descendants=walk(rid)
        actions=set(root.get('declared_root_actions',[o['type'] for o in root['operations']]))
        # A source-backed preservation restriction on edited regions does not
        # grant new editing rights, and can narrow an EDIT deliverable.
        preserved={nid for nid in descendants if any(o['type']=='PRESERVE' for o in inventory[nid]['operations'])}
        if 'EDIT' in actions and preserved:actions.add('PRESERVE')
        for nid in descendants:
            for op in inventory[nid]['operations']:
                if op['type'] not in actions and op['type']!='REFERENCE':
                    pending.append({'stage':'descendant_action','inventory_id':nid,
                        'action':op['type'],'state':'UNKNOWN',
                        'reason':'Descendant action not allowed by deliverable action scope'})
        for action in sorted(actions):
            if action=='REFERENCE':continue
            aid=add([rid,action],kind='ACTION',label=action,action=action,
                terminal=action in TERMINAL_ACTIONS,
                dimensions=sorted(ACTION_DIMENSIONS[action]),
                semantic_scope_independently_verified=False)
            connect(rid,aid)
            if action in TERMINAL_ACTIONS:continue
            if action=='INSERT':
                seen_materials=set()
                for d in proposals.get(rid,[]):
                    for g in d.get('material_groups',[]):
                        try:
                            label=_text(g,'label');refs=_discovery_refs(g.get('source_refs'),bundle)
                        except (ValueError,KeyError,TypeError) as e:
                            pending.append({'stage':'material_group','proposal_id':g.get('id'),'state':'UNKNOWN','error':str(e)});continue
                        combination=g.get('combination','UNSPECIFIED')
                        if combination not in {'ALL','ANY','UNSPECIFIED'}:
                            combination='UNSPECIFIED'
                        gid=add([rid,action,'group',label],kind='MATERIAL_GROUP',label=label,source_refs=refs,
                            combination=combination,
                            require_all_members=combination=='ALL',
                            requires_combination_resolution=combination=='UNSPECIFIED')
                        connect(aid,gid)
                        for material in g.get('items',[]):
                            try:
                                name=_text(material,'label');mrefs=_discovery_refs(material.get('source_refs'),bundle)
                                signature=(gid,name)
                                if signature in seen_materials:continue
                                seen_materials.add(signature)
                                mid=add([rid,action,label,name],kind='MATERIAL_REQUIREMENT',label=name,
                                    source_refs=mrefs,state='UNKNOWN',presence_verified=False,
                                    source_fields_editable=False,
                                    individually_mandatory=combination=='ALL')
                                connect(gid,mid)
                            except (ValueError,KeyError,TypeError) as e:
                                pending.append({'stage':'material','proposal_id':material.get('id'),'state':'UNKNOWN','error':str(e)})
                if not seen_materials:
                    pending.append({'stage':'INSERT','deliverable':rid,'state':'UNKNOWN',
                                    'reason':'No grounded insertion material requirements'})
                continue
            regions={nid for nid in descendants-{rid} if any(o['type']==action for o in inventory[nid]['operations'])}
            if not regions:
                pending.append({'stage':action,'deliverable':rid,'state':'UNKNOWN',
                                'reason':'No source-bound internal action region; root role alone is insufficient'})
            for region in sorted(regions):
                region_node=inventory[region]
                sid=add([rid,action,region],kind='ACTION_REGION',label=region_node['label'],
                    inventory_id=region,anchor=region_node.get('anchor'))
                connect(aid,sid)
                if action=='FILL':
                    if region_node['kind']=='PROPERTY':
                        fid=add([rid,action,'field',region],kind='FIELD_CANDIDATE',label=region_node['label'],
                            inventory_id=region,anchor=region_node.get('anchor'),
                            requires_task_requirement_binding=True,acceptance_requirement_verified=False)
                        connect(sid,fid)
                    rows=[nid for nid in contains.get(region,[]) if inventory[nid]['kind']=='RECORD' and not inventory[nid].get('empty')]
                    # A scalar-field form region is itself one fillable record.
                    if not rows and region_node['kind']=='RECORD':rows=[region]
                    for row in rows:
                        rnode=inventory[row]
                        rowid=add([rid,action,'row',row],kind='FILL_RECORD',label=rnode['label'],
                            inventory_id=row,anchor=rnode.get('anchor'))
                        connect(sid,rowid)
                        for field in contains.get(row,[]):
                            f=inventory[field]
                            if f['kind'] not in {'PROPERTY','COLLECTION'}:continue
                            fid=add([rid,action,'field',field],kind='FIELD_CANDIDATE',label=f['label'],
                                inventory_id=field,anchor=f.get('anchor'),
                                requires_task_requirement_binding=True,acceptance_requirement_verified=False)
                            connect(rowid,fid)
                elif action in {'EDIT','PRESERVE'}:
                    for attr in sorted(walk(region)):
                        f=inventory[attr]
                        # An empty list-valued property is still observable;
                        # otherwise an absent interaction/media attribute would
                        # disappear exactly when it is worth comparing.
                        if f['kind'] not in {'PROPERTY','COLLECTION'}:continue
                        fid=add([rid,action,'property',attr],kind='PROPERTY_CANDIDATE',label=f['label'],
                            inventory_id=attr,anchor=f.get('anchor'),
                            requires_task_requirement_binding=True,acceptance_requirement_verified=False)
                        connect(sid,fid)
    return {'schema':'action_inspection_tree_v1','task_id':bundle['task_id'],'run_id':bundle['run_id'],
        'task_root':task,'nodes':nodes,'edges':edges,'pending':pending,
        'terminal_actions':sorted(TERMINAL_ACTIONS),'questions_generated':False,
        'reference_delivery_checks':False,'semantic_scope_independently_verified':False,
        'observed_properties_are_not_automatic_requirements':True}
