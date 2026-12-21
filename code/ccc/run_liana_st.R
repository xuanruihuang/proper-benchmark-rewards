# L3: run liana 0.1.9 on the source-target dataset as OP v1 liana.R does
# (custom = mouse-homolog Consensus resource, expr_prop 0.1, base e, nperms 1000). Same as run_liana.R
# except for the input file, the resource and the output name.
# usage: Rscript run_liana_st.R <method>
args <- commandArgs(trailingOnly = TRUE)
meth <- args[1]
suppressPackageStartupMessages({library(hdf5r); library(Matrix); library(SingleCellExperiment); library(dplyr); library(liana)})
ROOT <- "/dev/shm/hxr_opd/ccc"
D <- "/data/hxr/openproblems_denoise/data/ccc_st"
f <- H5File$new(file.path(D, "prep_st_for_r.h5"), "r")
genes <- f[["genes"]]$read(); cells <- f[["cells"]]$read()
lab <- f[["label"]]$read(); lev <- f[["label_levels"]]$read()
mk <- function(g) new("dgCMatrix", i = as.integer(f[[paste0(g, "/indices")]]$read()),
                      p = as.integer(f[[paste0(g, "/indptr")]]$read()), x = f[[paste0(g, "/data")]]$read(),
                      Dim = c(length(genes), length(cells)), Dimnames = list(genes, cells))
cnt <- mk("counts"); lc <- mk("logcounts"); f$close_all()
sce <- SingleCellExperiment(assays = list(counts = cnt, logcounts = lc),
                            colData = S4Vectors::DataFrame(label = factor(lab, levels = lev)))
op_resource <- readRDS(file.path(D, "consensus_liana019_mouse.rds"))
t0 <- Sys.time()
extra <- switch(meth, cellphonedb = list(complex_policy = "min"), list())
liana_res <- do.call(liana_wrap, c(list(sce, method = meth, resource = "custom", external_resource = op_resource,
                      expr_prop = 0.1, idents_col = "label", base = 2.718282,
                      permutation.params = list(nperms = 1000)), extra))
liana_res <- liana_res %>% dplyr::select(-any_of(c("ligand", "receptor"))) %>%
  dplyr::rename(ligand = ligand.complex, receptor = receptor.complex)
out <- file.path("/data/hxr/openproblems_denoise/out/ccc_st", sprintf("liana_st_%s.csv", meth))
write.csv(as.data.frame(liana_res), out, row.names = FALSE)
cat("done", meth, nrow(liana_res), format(Sys.time() - t0), "\n")
