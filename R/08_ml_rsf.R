## Machine-learning part, step 2: competing-risks random survival forests (randomForestSRC).
## For every <task>__<variant>__train.csv without a prediction file: one forest per status column
## (one, or M imputations), predicted 5-year cancer-death risk for the test patients, averaged.
L <- Sys.getenv("R_LIBS_USER"); if (nzchar(L)) { dir.create(L, recursive = TRUE, showWarnings = FALSE); .libPaths(c(L, .libPaths())) }
if (!requireNamespace("randomForestSRC", quietly = TRUE)) {
  ## Recent randomForestSRC imports DiagrammeR/data.tree only to draw trees; their dependencies need
  ## cmake, which the cluster lacks. Install the CRAN source with those two imports removed.
  repo <- "https://cloud.r-project.org"
  v <- available.packages(repos = repo)["randomForestSRC", "Version"]
  tdir <- tempfile(); dir.create(tdir); tgz <- file.path(tdir, "rf.tar.gz")
  download.file(sprintf("%s/src/contrib/randomForestSRC_%s.tar.gz", repo, v), tgz, mode = "wb")
  untar(tgz, exdir = tdir); src <- file.path(tdir, "randomForestSRC")
  ns <- paste(readLines(file.path(src, "NAMESPACE")), collapse = "\n")
  ns <- gsub('importFrom\\("(data\\.tree|DiagrammeR)"[^)]*\\)\\s*', "", ns)
  ns <- gsub('import\\((data\\.tree|DiagrammeR)\\)\\s*', "", ns)
  writeLines(ns, file.path(src, "NAMESPACE"))
  de <- readLines(file.path(src, "DESCRIPTION"))
  de <- gsub(",\\s*(data\\.tree|DiagrammeR)(\\s*\\([^)]*\\))?", "", de)
  de <- gsub("(data\\.tree|DiagrammeR)(\\s*\\([^)]*\\))?\\s*,\\s*", "", de)
  writeLines(de, file.path(src, "DESCRIPTION"))
  install.packages(src, lib = .libPaths()[1], repos = NULL, type = "source")
}
suppressPackageStartupMessages({ library(randomForestSRC); library(survival) })
cat("randomForestSRC", as.character(packageVersion("randomForestSRC")), "\n")
set.seed(100)
args <- commandArgs(TRUE); dir <- args[1]
ncores <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "4")); options(rf.cores = ncores, mc.cores = 1)
files <- sort(list.files(dir, pattern = "__train\\.csv$", full.names = TRUE))
cat(length(files), "training files in", dir, "\n")
for (f in files) {
  out <- sub("__train\\.csv$", "__pred.csv", f)
  if (file.exists(out)) next
  tr <- read.csv(f, check.names = FALSE); te <- read.csv(sub("__train", "__test", f), check.names = FALSE)
  scols <- grep("^status", names(tr), value = TRUE); feats <- setdiff(names(tr), c("time", scols))
  preds <- sapply(scols, function(sc) {
    d <- data.frame(time = tr$time, status = tr[[sc]], tr[, feats, drop = FALSE], check.names = FALSE)
    fit <- rfsrc(Surv(time, status) ~ ., data = d, ntree = 300, nodesize = 15, nsplit = 10,
                 splitrule = if (any(d$status == 2)) "logrankCR" else "logrank", seed = -100)
    p <- predict(fit, newdata = te[, feats, drop = FALSE])
    sapply(c(3, 5), function(h) {
      j <- max(which(p$time.interest <= h))
      if (!is.null(p$cif)) p$cif[, j, 1] else 1 - p$survival[, j]
    })                                                    # [n_test, 2]: 3- and 5-year risk
  }, simplify = "array")
  preds <- array(preds, dim = c(nrow(te), 2, length(scols)))
  write.csv(data.frame(cif3 = rowMeans(preds[, 1, , drop = FALSE]), cif5 = rowMeans(preds[, 2, , drop = FALSE])),
            out, row.names = FALSE)
  cat(format(Sys.time(), "%H:%M:%S"), basename(out), "forests:", length(scols), "\n")
}
cat("RSF DONE\n")
