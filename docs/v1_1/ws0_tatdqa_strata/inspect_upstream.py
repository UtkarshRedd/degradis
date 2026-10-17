import json, collections, sys
p = sys.argv[1]
data = json.load(open(p, encoding='utf-8'))
print('n docs', len(data))
qkeys = collections.Counter(); dkeys = collections.Counter(); nq = 0
af = collections.Counter(); at = collections.Counter(); pages = collections.Counter()
for d in data:
    dkeys.update(d.keys()); dkeys.update('doc.'+k for k in d['doc'].keys())
    pages[d['doc'].get('page')] += 1
    for q in d['questions']:
        nq += 1; qkeys.update(q.keys())
        af[q.get('answer_from')] += 1; at[q.get('answer_type')] += 1
print('n questions', nq)
print('doc keys', dict(dkeys))
print('question keys', dict(qkeys))
print('answer_from', dict(af))
print('answer_type', dict(at))
print('pages', sorted(pages.items())[:20])
uids = collections.Counter(d['doc']['uid'] for d in data)
print('unique doc uids', len(uids), 'uid+page unique', len({(d['doc']['uid'], d['doc']['page']) for d in data}))
# sample block_mapping
q0 = data[0]['questions'][0]
print(json.dumps(q0, indent=1)[:1500])
