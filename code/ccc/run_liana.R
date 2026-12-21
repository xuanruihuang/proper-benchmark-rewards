# Run liana 0.1.9 exactly as OP v1 liana.R does (custom = Consensus resource, expr_prop 0.1, base e, nperms 1000)
# usage: Rscript run_liana.R <method> <shuffle:0/1>
args <- commandArgs(trailingOnly = TRUE)
meth <- args[1]; shuf <- as.integer(args[2])
suppressPackageStartupMessages({library(hdf5r); library(Matrix); library(SingleCellExperiment); library(dplyr); library(liana)})
ROOT <- "/dev/shm/hxr_opd/ccc"
f <- H5File$new(file.path(ROOT, "data/prep_for_r.h5"), "r")
genes <- f[["genes"]]$read(); cells <- f[["cells"]]$read()
lab <- f[["label"]]$read(); lev <- f[["label_levels"]]$read()
mk <- function(g) new("dgCMatrix", i = as.integer(f[[paste0(g, "/indices")]]$read()),
                      p = as.integer(f[[paste0(g, "/indptr")]]$read()), x = f[[paste0(g, "/data")]]$read(),
                      Dim = c(length(genes), length(cells)), Dimnames = list(genes, cells))
cnt <- mk("counts"); lc <- mk("logcounts"); f$close_all()
if (shuf >= 1) { set.seed(shuf); lab <- sample(lab) }  # shuf = seed
sce <- SingleCellExperiment(assays = list(counts = cnt, logcounts = lc),
                            colData = S4Vectors::DataFrame(label = factor(lab, levels = lev)))
op_resource <- liana::select_resource('Consensus')[[1]] %>%
  dplyr::mutate(ligand_genesymbol = source_genesymbol, receptor_genesymbol = target_genesymbol)
t0 <- Sys.time()
extra <- switch(meth, cellphonedb = list(complex_policy = "min"), list())
liana_res <- do.call(liana_wrap, c(list(sce, method = meth, resource = "custom", external_resource = op_resource,
                      expr_prop = 0.1, idents_col = "label", base = 2.718282,
                      permutation.params = list(nperms = 1000)), extra))
liana_res <- liana_res %>% dplyr::select(-any_of(c("ligand", "receptor"))) %>%
  dplyr::rename(ligand = ligand.complex, receptor = receptor.complex)
out <- file.path(ROOT, "out", sprintf("liana_%s_shuf%d.csv", meth, shuf))
write.csv(as.data.frame(liana_res), out, row.names = FALSE)
cat("done", meth, shuf, nrow(liana_res), format(Sys.time() - t0), "\n")
