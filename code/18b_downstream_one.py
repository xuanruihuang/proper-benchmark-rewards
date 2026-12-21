"""One method of 18_downstream.py (same classifier), for a method missing from its output. Usage: 18b <dataset> <seed> <method>"""
import os, sys, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "18_downstream.py")).read()
m = sys.argv[3]
head = src.split('res = dict(dataset=name')[0]
exec(compile(head, "18_head", "exec"))
r = score(M.METHODS[m](Xtr.copy(), seed))
json.dump(r, open(os.path.join(opd.ROOT, "out", "downstream", "%s_s%d_%s.one.json" % (name, seed, m)), "w"))
print("DONE", name, seed, m, r)
