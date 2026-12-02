## =====================================================================
## TCGA competing risks with missing cause of death -- stage 1: data
## Selorm Buaka (PhD Student, UNC)
##
## Downloads (open access, NCI GDC):
##   TCGA-CDR (Liu et al. 2018, Cell)          clinical + curated survival endpoints
##   PanCanAtlas EB++ RNA-seq matrix            ~20,000 genes x ~11,000 tumors
##   PanCanAtlas merged sample quality notes    to drop flagged aliquots
## Builds, per patient:
##   time  = OS.time (days); status = censored / cancer death / other death / cause unknown
##           (cause from DSS: 1 = died of the cancer, 0 = died of something else, NA = unknown)
##   expected natural mortality from the US population life table (survival::survexp.us):
##           h_pop = population hazard at the time of death/censoring (per year)
##           H_pop = population cumulative hazard from diagnosis to that time
## Output: patients.rds, rna_<TYPE>.rds (primary tumors with an OS record), summary table.
## =====================================================================
suppressPackageStartupMessages({ library(survival); library(data.table) })
set.seed(100)
OUT <- Sys.getenv("TCGA_OUT", file.path(Sys.getenv("HOME"), "tcga_cr"))
RAW <- file.path(OUT, "raw"); dir.create(RAW, recursive = TRUE, showWarnings = FALSE)
log_file <- file.path(OUT, "log_01_data.txt"); cat("", file = log_file)
say <- function(...) { m <- paste0(format(Sys.time(), "%H:%M:%S"), "  ", ...); cat(m, "\n"); cat(m, "\n", file = log_file, append = TRUE) }

## ---- packages (user library on the cluster)
L <- Sys.getenv("R_LIBS_USER"); if (nzchar(L)) { dir.create(L, recursive = TRUE, showWarnings = FALSE); .libPaths(c(L, .libPaths())) }
if (!requireNamespace("readxl", quietly = TRUE)) install.packages("readxl", lib = L, repos = "https://cloud.r-project.org")

## ---- downloads
FILES <- c(cdr = "1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
           rna = "3586c0da-64d0-4b74-a449-5ff4d9136611",
           qc  = "1a7d7be8-675d-4e60-a105-19d4121bdebf")
NAMES <- c(cdr = "TCGA-CDR-SupplementalTableS1.xlsx",
           rna = "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv",
           qc  = "merged_sample_quality_annotations.tsv")
# expected size from the GDC files API; download with curl, resuming after dropped connections
gdc_size <- function(id) {
  j <- tryCatch(system2("curl", c("-sfL", paste0("https://api.gdc.cancer.gov/files/", id, "?fields=file_size")),
                        stdout = TRUE), error = function(e) "")
  m <- regmatches(paste(j, collapse = ""), regexpr('"file_size": *[0-9]+', paste(j, collapse = "")))
  if (length(m)) as.numeric(sub('.*: *', '', m)) else NA_real_
}
for (k in names(FILES)) {
  f <- file.path(RAW, NAMES[[k]])
  want <- gdc_size(FILES[[k]])
  have <- if (file.exists(f)) file.size(f) else 0
  tries <- 0
  while ((is.na(want) && have == 0) || (!is.na(want) && have < want)) {
    tries <- tries + 1
    if (tries > 30) stop("download of ", NAMES[[k]], " kept failing (", have, " of ", want, " bytes)")
    say(sprintf("downloading %s (attempt %d, have %.0f of %.0f MB)", NAMES[[k]], tries, have / 1e6, want / 1e6))
    system2("curl", c("-sSfL", "-C", "-", "--connect-timeout", "60", "-o", shQuote(f),
                      paste0("https://api.gdc.cancer.gov/data/", FILES[[k]])))
    have <- if (file.exists(f)) file.size(f) else 0
    if (!is.na(want) && have < want) Sys.sleep(15)
    if (is.na(want) && have > 0) break
  }
  say(sprintf("%-60s %8.1f MB", NAMES[[k]], file.size(f) / 1e6))
}

## ---- clinical + endpoints
cdr <- as.data.table(readxl::read_excel(file.path(RAW, NAMES[["cdr"]]), sheet = 1, guess_max = 20000))
num <- function(x) suppressWarnings(as.numeric(x))
cdr[, `:=`(OS = num(OS), OS.time = num(OS.time), DSS = num(DSS),
           age = num(age_at_initial_pathologic_diagnosis), dx_year = num(initial_pathologic_dx_year))]
cdr <- cdr[!is.na(OS) & !is.na(OS.time) & OS.time > 0]
cdr[, status := fifelse(OS == 0, "censored",
                 fifelse(is.na(DSS), "cause_unknown", fifelse(DSS == 1, "cancer_death", "other_death")))]
cdr[, sex := fifelse(tolower(gender) == "male", "male", fifelse(tolower(gender) == "female", "female", NA_character_))]
say("patients with an OS record: ", nrow(cdr), "; deaths: ", sum(cdr$OS == 1))

## ---- expected natural mortality from the US life table (survexp.us: daily rates by age, sex, year)
rt <- survival::survexp.us
ages <- as.numeric(dimnames(rt)[[1]]); yrs <- as.numeric(dimnames(rt)[[3]])
pop_rate <- function(age_y, sex, year) {               # annual hazard; years outside the table use the nearest year
  a <- pmin(pmax(floor(age_y), min(ages)), max(ages)) - min(ages) + 1
  y <- findInterval(pmin(pmax(year, min(yrs)), max(yrs)), yrs)
  s <- ifelse(sex == "male", 1, 2)
  rt[cbind(a, s, y)] * 365.25
}
ok <- !is.na(cdr$age) & !is.na(cdr$sex)
dxy <- ifelse(is.na(cdr$dx_year), median(cdr$dx_year, na.rm = TRUE), cdr$dx_year)
Ty <- cdr$OS.time / 365.25
cdr[, h_pop := NA_real_][, H_pop := NA_real_]
cdr$h_pop[ok] <- pop_rate(cdr$age[ok] + Ty[ok], cdr$sex[ok], dxy[ok] + Ty[ok])
grid <- seq(0, 1, length.out = 21)                     # integrate the rate over follow-up (trapezoid, 20 steps)
H <- 0
for (i in seq_along(grid)[-1]) {
  t0 <- Ty * grid[i - 1]; t1 <- Ty * grid[i]
  H <- H + (t1 - t0) * 0.5 * (pop_rate(cdr$age + t0, cdr$sex, dxy + t0) + pop_rate(cdr$age + t1, cdr$sex, dxy + t1))
}
cdr$H_pop[ok] <- H[ok]
saveRDS(cdr, file.path(OUT, "patients.rds"))

## ---- RNA: primary tumours (sample type 01), one aliquot per patient, quality-flagged aliquots removed
qc <- fread(file.path(RAW, NAMES[["qc"]]))
bad <- character(0)
if ("Do_not_use" %in% names(qc)) bad <- qc[toupper(as.character(Do_not_use)) %in% c("TRUE", "T", "1"), aliquot_barcode]
hdr <- names(fread(file.path(RAW, NAMES[["rna"]]), nrows = 0))
samp <- hdr[-1]
prim <- samp[substr(samp, 14, 15) == "01" & !(samp %in% bad)]
pid <- substr(prim, 1, 12)
prim <- prim[!duplicated(pid)]; pid <- substr(prim, 1, 12)
keep <- prim[pid %in% cdr$bcr_patient_barcode]
say("RNA: ", length(samp), " aliquots; ", length(keep), " primary tumours matched to a patient with OS (", length(bad), " flagged aliquots dropped)")
rna <- fread(file.path(RAW, NAMES[["rna"]]), select = c(hdr[1], keep))
genes <- rna[[1]]; m <- as.matrix(rna[, -1]); rownames(m) <- genes; colnames(m) <- substr(colnames(m), 1, 12)
rm(rna); invisible(gc())
m <- log2(pmax(m, 0) + 1)                              # log2(normalised expression + 1)
say("expression matrix: ", nrow(m), " genes x ", ncol(m), " tumours; NA share ", sprintf("%.3f", mean(is.na(m))))
cdr[, has_rna := bcr_patient_barcode %in% colnames(m)]
for (ty in sort(unique(cdr$type))) {
  ids <- cdr[type == ty & has_rna == TRUE, bcr_patient_barcode]
  if (length(ids) >= 30) saveRDS(m[, ids, drop = FALSE], file.path(OUT, paste0("rna_", ty, ".rds")))
}
saveRDS(cdr, file.path(OUT, "patients.rds"))

## ---- summary: deaths by cause, by cancer type (patients with RNA)
d <- cdr[has_rna == TRUE]
s <- d[, .(patients = .N, deaths = sum(OS == 1), cancer = sum(status == "cancer_death"),
           other = sum(status == "other_death"), unknown = sum(status == "cause_unknown"),
           median_age = median(age, na.rm = TRUE)), by = type]
s[, `:=`(share_unknown = round(unknown / pmax(deaths, 1), 3), share_other_known = round(other / pmax(cancer + other, 1), 3))]
setorder(s, -unknown)
fwrite(s, file.path(OUT, "summary_by_cancer.csv"))
say("deaths by cause, all cancers with RNA:")
tot <- d[, .(deaths = sum(OS == 1), cancer = sum(status == "cancer_death"), other = sum(status == "other_death"), unknown = sum(status == "cause_unknown"))]
say(paste(names(tot), unlist(tot), collapse = "  "))
capture.output(print(s, nrows = 50), file = file.path(OUT, "summary_by_cancer.txt"))
cat(readLines(file.path(OUT, "summary_by_cancer.txt")), sep = "\n")
say("expected natural (life-table) deaths over follow-up, all patients: ", round(sum(cdr$H_pop, na.rm = TRUE)),
    "  vs other-cause deaths recorded: ", sum(cdr$status == "other_death"))
say("DONE stage 1. Output: ", OUT)
