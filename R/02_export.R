## Stage 2a: export analysis files for Python (one cancer type at a time).
## Writes export/patients.csv (all types) and export/expr_<TYPE>.tsv.gz (genes x patients, log2).
suppressPackageStartupMessages(library(data.table))
OUT <- Sys.getenv("TCGA_OUT"); EX <- file.path(OUT, "export"); dir.create(EX, showWarnings = FALSE)
types <- strsplit(Sys.getenv("TYPES", "LUSC,LUAD,HNSC"), ",")[[1]]
cdr <- as.data.table(readRDS(file.path(OUT, "patients.rds")))
st <- if ("ajcc_pathologic_tumor_stage" %in% names(cdr)) as.character(cdr$ajcc_pathologic_tumor_stage) else rep(NA_character_, nrow(cdr))
cl <- if ("clinical_stage" %in% names(cdr)) as.character(cdr$clinical_stage) else rep(NA_character_, nrow(cdr))
use <- ifelse(grepl("Stage", st), st, cl)
cdr[, stage := fifelse(grepl("Stage IV|Stage III", use), "late", fifelse(grepl("Stage I", use), "early", "unknown"))]
p <- cdr[, .(barcode = bcr_patient_barcode, type, time_years = OS.time / 365.25, status, age, sex,
             dx_year, stage, has_rna)]
fwrite(p, file.path(EX, "patients.csv"))
for (ty in types) {
  f <- file.path(OUT, paste0("rna_", ty, ".rds"))
  if (!file.exists(f)) { cat("no RNA file for", ty, "\n"); next }
  m <- readRDS(f)
  d <- data.table(gene = rownames(m), round(m, 4)); setnames(d, c("gene", colnames(m)))
  fwrite(d, file.path(EX, paste0("expr_", ty, ".tsv.gz")), sep = "\t")
  cat(ty, ":", nrow(m), "genes x", ncol(m), "patients; stage:", paste(names(table(p[barcode %in% colnames(m), stage])), table(p[barcode %in% colnames(m), stage]), collapse = " "), "\n")
}
