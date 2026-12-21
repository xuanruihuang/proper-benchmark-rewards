# L3: the v1 resource for target_organism != 9606 (OP _common/utils.py ligand_receptor_resource):
# liana::generate_homologs(Consensus, target_organism) then ligand/receptor_genesymbol columns.
args <- commandArgs(trailingOnly = TRUE)
org <- as.integer(args[1])  # 10090 for the mouse brain atlas
suppressPackageStartupMessages({library(dplyr); library(liana); library(OmnipathR)})
# keep the OmnipathR cache inside the allowed tree
dir.create("/dev/shm/hxr_opd/ccc/omnipathr_cache", showWarnings = FALSE)
OmnipathR::omnipath_set_cachedir("/dev/shm/hxr_opd/ccc/omnipathr_cache")
# OmnipathR 3.5.25 ncbi_taxid() resolves every input by scraping ensembl.org/info/about/species.html,
# whose table layout has changed (html_table on xml_missing). The inputs here are already NCBI taxids
# (9606, 10090), so the lookup is the identity; patch it to that and nothing else.
assignInNamespace("ncbi_taxid", function(name) as.integer(name), ns = "OmnipathR")
# OmnipathR's HomoloGene URL (.../HomoloGene/current/homologene.data) now returns 404; NCBI keeps only the
# final build (68), downloaded to data/ccc_st/homologene_build68.data. Read it with homologene_raw()'s
# header and column types.
assignInNamespace("homologene_raw", function() {
  readr::read_tsv("/data/hxr/openproblems_denoise/data/ccc_st/homologene_build68.data",
                  col_names = c("hgroup", "ncbi_taxid", "entrez", "genesymbol", "gi", "refseqp"),
                  col_types = readr::cols(hgroup = readr::col_integer(), ncbi_taxid = readr::col_integer(),
                                          entrez = readr::col_character(), gi = readr::col_character()))
}, ns = "OmnipathR")
op_resource <- liana::generate_homologs(op_resource = liana::select_resource('Consensus')[[1]],
                                        target_organism = org)
op_resource <- dplyr::mutate(op_resource, ligand_genesymbol = source_genesymbol,
                             receptor_genesymbol = target_genesymbol)
cat("\nresource rows", nrow(op_resource), "\n")
saveRDS(op_resource, "/data/hxr/openproblems_denoise/data/ccc_st/consensus_liana019_mouse.rds")
write.csv(as.data.frame(op_resource[, c("source_genesymbol","target_genesymbol","ligand_genesymbol","receptor_genesymbol")]),
          "/data/hxr/openproblems_denoise/data/ccc_st/consensus_liana019_mouse.csv", row.names = FALSE)
