# Render generated result tables with base R.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3 || !args[1] %in% c("sampling", "memory")) {
  stop("Usage: Rscript figures/plot_results.R sampling|memory INPUT_CSV OUTPUT_DIRECTORY")
}
kind <- args[1]
data <- read.csv(args[2], stringsAsFactors = FALSE)
dir.create(args[3], recursive = TRUE, showWarnings = FALSE)
capacities <- sort(unique(data[[if (kind == "sampling") "target_K" else "K"]]))

panel <- function(values, row_labels, x_label, y_label, title, limits) {
  palette <- colorRampPalette(c("#f7fbff", "#91bfda", "#174a7c"))(100)
  n <- nrow(values)
  plot.new()
  plot.window(c(.5, ncol(values) + 1.65), c(.5, n + .5), asp = 1)
  for (r in seq_len(n)) {
    y <- n - r + 1
    for (x in seq_len(ncol(values))) {
      z <- values[r, x]
      fraction <- (z - limits[1]) / diff(limits)
      fill <- if (is.na(z)) "#eeeeee" else palette[max(1, min(100, ceiling(100 * fraction)))]
      rect(x - .5, y - .5, x + .5, y + .5, col = fill, border = "white")
      text(x, y, if (is.na(z)) "—" else formatC(z, digits = 3, format = "f"),
           col = if (!is.na(z) && fraction > .72) "white" else "#161616", cex = .78)
    }
  }
  x0 <- ncol(values) + .7
  y <- seq(.6, n + .4, length.out = 101)
  rect(x0, y[-101], x0 + .23, y[-1], col = palette, border = NA)
  text(x0 + .33, c(y[1], y[101]), formatC(limits, digits = 2, format = "f"), adj = 0, cex = .67)
  axis(1, seq_along(capacities), capacities, tick = FALSE, pos = .5, mgp = c(0, .45, 0))
  axis(2, seq_len(n), rev(row_labels), las = 1, tick = FALSE, pos = .5, mgp = c(0, .45, 0))
  text(mean(seq_along(capacities)), -.25, x_label, xpd = NA)
  text(-.68, (n + 1) / 2, y_label, srt = 90, xpd = NA)
  title(main = title, cex.main = 1)
}

for (sd in sort(unique(data$sigma))) {
  table <- data[data$sigma == sd, ]
  for (metric in c("reward", "N", "J")) {
    label <- c(reward = "Normalized reward", N = "Observations", J = "Utility")[[metric]]
    column <- if (kind == "sampling" && metric == "N") "observations" else metric
    finite <- table[[column]][is.finite(table[[column]])]
    limits <- if (length(finite)) range(finite) else c(0, 1)
    if (diff(limits) == 0) limits <- limits + c(-.01, .01)
    png(file.path(args[3], sprintf("%s_SD%s_%s.png", kind, sd, metric)),
        width = if (kind == "sampling") 2100 else 1400, height = 750, res = 145)
    par(mfrow = c(1, if (kind == "sampling") 3 else 2), mar = c(4.5, 5, 3, 1.5))
    if (kind == "sampling") {
      donors <- c(as.character(capacities), "U", "native")
      for (view in c("0", "1", "combined")) {
        group <- table[table$view == view, ]
        values <- matrix(NA_real_, length(donors), length(capacities))
        values[cbind(match(group$donor_K, donors), match(group$target_K, capacities))] <- group[[column]]
        panel(values, c(capacities, "Universal", "Native"), "Held-out memory K",
              "Training memory K", paste(label, if (view == "combined") "· Combined" else paste("· Fold", view)), limits)
      }
    } else {
      for (method in c("replay", "closed_loop")) {
        group <- table[table$method == method, ]
        values <- matrix(NA_real_, length(capacities), length(capacities))
        values[cbind(match(group$donor_K, capacities), match(group$K, capacities))] <- group[[column]]
        panel(values, capacities, "Receiving memory K", "Donor sampling K",
              paste(label, if (method == "replay") "· Replay" else "· Closed loop"), limits)
      }
    }
    dev.off()
  }
}
