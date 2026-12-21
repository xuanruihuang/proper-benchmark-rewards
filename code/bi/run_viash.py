"""Run an Open Problems viash component script verbatim, replacing only its VIASH START/END block
with the given par/meta. Usage: python run_viash.py <script.py> <json with {"par":..., "meta":...}>"""
import sys, json, re, types, os
script, cfgfile = sys.argv[1], sys.argv[2]
cfg = json.load(open(cfgfile))
par, meta = cfg["par"], cfg.get("meta", {})

# stub of openproblems.project.read_viash_config (only used by process_dataset)
def _read_viash_config(path):
    import yaml
    c = yaml.safe_load(open(path))
    args = list(c.get("arguments", []))
    for g in c.get("argument_groups", []):
        args += g.get("arguments", [])
    for a in args:
        a["clean_name"] = re.sub(r"^-+", "", a["name"])
    c["all_arguments"] = args
    return c
op = types.ModuleType("openproblems"); op.project = types.SimpleNamespace(read_viash_config=_read_viash_config)
sys.modules["openproblems"] = op

# census through the local http proxy (connection detail only)
if cfg.get("census_proxy"):
    import cellxgene_census
    _orig = cellxgene_census.open_soma
    def _open(*a, **k):
        k.setdefault("tiledb_config", {"vfs.s3.proxy_host": "127.0.0.1", "vfs.s3.proxy_port": "27891",
                                       "vfs.s3.proxy_scheme": "http", "vfs.s3.region": "us-west-2",
                                       "vfs.s3.no_sign_request": "true"})
        return _orig(*a, **k)
    cellxgene_census.open_soma = _open

src = open(script).read()
src, n = re.subn(r"#+ *VIASH START.*?#+ *VIASH END", "", src, flags=re.S)
assert n == 1, f"VIASH block not found exactly once ({n})"
g = {"__name__": "__main__", "__file__": script, "par": par, "meta": meta}
exec(compile(src, script, "exec"), g)
