# Export liana 0.1.9 'Consensus' resource (row order preserved) to CSV
r <- readRDS("/dev/shm/hxr_opd/ccc/src/liana-0.1.9/inst/omni_resources.rds")
cat(names(r), "\n")
x <- r[["Consensus"]]
cat(dim(x), "\n"); print(colnames(x))
x$ligand_genesymbol <- x$source_genesymbol
x$receptor_genesymbol <- x$target_genesymbol
write.csv(as.data.frame(x[, c("source_genesymbol","target_genesymbol","ligand_genesymbol","receptor_genesymbol")]),
          "/dev/shm/hxr_opd/ccc/data/consensus_liana019.csv", row.names = FALSE)
