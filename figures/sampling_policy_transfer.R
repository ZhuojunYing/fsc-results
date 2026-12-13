#!/usr/bin/env Rscript
library(ggplot2)

script <- if (sys.nframe()) sys.frame(1)$ofile else
  sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
folder <- if (is.null(script) || is.na(script)) getwd() else
  dirname(normalizePath(gsub("~+~", " ", script, fixed = TRUE)))
data <- read.csv(file.path(folder, "sampling_policy_transfer.csv"))
stopifnot(nrow(data) == 4, !anyDuplicated(data[c("training_memory_K", "test_memory_K")]))
output <- file.path(folder, "plots")
dir.create(output, showWarnings = FALSE)

data$test_memory_K <- factor(data$test_memory_K, levels = c(4, 16))
data$training_memory_K <- factor(data$training_memory_K, levels = c(16, 4))
data$text_colour <- ifelse(data$normalized_reward > mean(range(data$normalized_reward)),
                           "white", "black")

plot <- ggplot(data, aes(test_memory_K, training_memory_K, fill = normalized_reward)) +
  geom_tile() +
  geom_text(aes(label = sprintf("%.4f", normalized_reward), colour = text_colour),
            size = 7 / (72.27 / 25.4), show.legend = FALSE) +
  scale_colour_identity() +
  scale_fill_gradientn(colours = c("#F8F3F0", "#B6D7E8", "#4494C4", "#124782"),
                       name = "Normalized reward") +
  scale_x_discrete(expand = expansion(add = 0.5)) +
  scale_y_discrete(expand = expansion(add = 0.5)) +
  labs(x = "Test memory policy K", y = "Sampling-policy training memory K") +
  theme_classic(base_size = 8) +
  theme(text = element_text(colour = "#262626"),
        axis.text = element_text(size = 7, colour = "#595959"),
        axis.line = element_line(colour = "#BFBFBF", linewidth = 0.5),
        axis.ticks = element_blank(),
        legend.text = element_text(size = 7),
        legend.title = element_text(size = 7, face = "bold"),
        legend.key.size = grid::unit(7, "pt"),
        legend.title.position = "top", aspect.ratio = 1)

ggsave(file.path(output, "sampling_policy_transfer.png"), plot,
       width = 86, height = 59, units = "mm", dpi = 600, bg = "white")
