#!/usr/bin/env Rscript
# The Python bridge reads zero-based credible sets and checks ok.txt on completion.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: susie_rss.R <workdir>")
wd <- args[[1]]

suppressMessages(library(susieR))

# Record package versions even if fitting fails.
writeLines(c(as.character(utils::packageVersion("susieR")), R.version.string),
           file.path(wd, "software.txt"))

z <- scan(file.path(wd, "z.txt"), quiet = TRUE)
p <- length(z)
R <- as.matrix(read.table(file.path(wd, "R.txt")))
storage.mode(R) <- "double"
meta <- scan(file.path(wd, "meta.txt"), quiet = TRUE)
n <- meta[[1]]
L <- as.integer(meta[[2]])
coverage <- scan(file.path(wd, "coverage.txt"), quiet = TRUE)[[1]]

fit <- susie_rss(z = z, R = R, n = n, L = L)

pip <- susie_get_pip(fit)
writeLines(format(pip, digits = 17, scientific = TRUE), file.path(wd, "pip.txt"))

conv <- isTRUE(fit$converged)
writeLines(as.character(conv), file.path(wd, "converged.txt"))

cs <- susie_get_cs(fit, Xcorr = R, coverage = coverage)
lines <- character(0)
if (!is.null(cs$cs) && length(cs$cs) > 0L) {
  purity <- cs$purity   # data frame with column min.abs.corr (one row per CS)
  for (i in seq_along(cs$cs)) {
    idx0 <- sort(as.integer(cs$cs[[i]]) - 1L)   # to 0-based
    mac <- as.numeric(purity[i, "min.abs.corr"])
    lines <- c(lines, paste0(format(mac, digits = 17), "\t",
                             paste(idx0, collapse = " ")))
  }
}
writeLines(lines, file.path(wd, "cs.txt"))

writeLines("ok", file.path(wd, "ok.txt"))
