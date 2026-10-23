# Run a legacy Snakemake R script outside Snakemake: Rscript snakemake_mock.R script.R key=value ...
# Keys are input.x, output.x, params.x, wildcards.x.
args <- commandArgs(trailingOnly = TRUE)
setClass("Snakemake", representation(input = "list", output = "list", params = "list",
                                     wildcards = "list", scriptdir = "character"))
slots <- list(input = list(), output = list(), params = list(), wildcards = list())
for (a in args[-1]) {
  kv <- strsplit(a, "=", fixed = TRUE)[[1]]
  key <- strsplit(kv[1], ".", fixed = TRUE)[[1]]
  slots[[key[1]]][[key[2]]] <- kv[2]
}
snakemake <- new("Snakemake", input = slots$input, output = slots$output, params = slots$params,
                 wildcards = slots$wildcards, scriptdir = dirname(normalizePath(args[1])))
source(args[1])
