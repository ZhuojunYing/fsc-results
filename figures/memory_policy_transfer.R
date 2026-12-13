#!/usr/bin/env Rscript
library(ggplot2)

script <- if (sys.nframe()) sys.frame(1)$ofile else
  sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
folder <- if (is.null(script) || is.na(script)) getwd() else
  dirname(normalizePath(gsub("~+~", " ", script, fixed = TRUE)))
data <- read.csv(file.path(folder, "memory_policy_transfer.csv"))
output <- file.path(folder, "plots")
dir.create(output, showWarnings = FALSE)

data$memory_policy_K <- factor(data$memory_policy_K, levels = c(4, 8, 16, 32))
data$sampling_policy <- factor(data$sampling_policy,
                              levels = c("FSC sampling", "BMPS sampling"))

plot <- ggplot(data, aes(memory_policy_K, normalized_reward,
                         group = sampling_policy, linetype = sampling_policy)) +
  geom_line(colour = "black", linewidth = 0.5) +
  geom_linerange(aes(ymin = normalized_reward - normalized_reward_trial_SE,
                    ymax = normalized_reward + normalized_reward_trial_SE),
                colour = "black", linetype = "solid", linewidth = 0.5,
                show.legend = FALSE) +
  geom_point(colour = "black", size = 1.5, show.legend = FALSE) +
  scale_linetype_manual(values = c("FSC sampling" = "solid",
                                  "BMPS sampling" = "dashed"), name = NULL) +
  coord_cartesian(ylim = c(0.6004490871323339, 0.8537279327243734)) +
  labs(x = "Memory policy codebook size K", y = "Normalized reward") +
  theme_classic(base_size = 8) +
  theme(text = element_text(colour = "#262626"),
        axis.text = element_text(size = 7, colour = "#595959"),
        axis.line = element_line(colour = "#BFBFBF", linewidth = 0.5),
        axis.ticks = element_blank(),
        legend.position = "top", legend.text = element_text(size = 7),
        legend.key.width = grid::unit(12, "mm"), aspect.ratio = 0.92)

ggsave(file.path(output, "memory_policy_transfer.png"), plot,
       width = 83, height = 82, units = "mm", dpi = 600, bg = "white")
