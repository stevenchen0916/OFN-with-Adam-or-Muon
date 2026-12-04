# Run from the repository root: Rscript revision_figures/plot_revision.R
library(ggplot2)
library(jsonlite)
library(patchwork)

benchmark <- c(heat = "Heat equation", burgers = "Forced viscous Burgers")

read_results <- function(pde, filename) {
  directory <- if (pde == "heat") "results" else "burgers/results"
  read.csv(file.path(directory, filename))
}

groups <- c("deeponet_adam", "deeponet_muon_adam", "deeponet_output_muon_adam",
            "mionet_adam", "mionet_muon_adam", "full_adam", "full_muon_adam",
            "noflow_adam", "noflow_muon_adam")
architecture <- setNames(rep(c("DeepONet", "MIONet", "Full OFN", "No-Flow OFN"),
                             c(3, 2, 2, 2)), groups)
optimizer <- setNames(c("Adam", "Muon-Adam", "Outputs only",
                        rep(c("Adam", "Muon-Adam"), 3)), groups)
study_colours <- setNames(c("#227486", "#B64C32"), benchmark)

style <- theme_minimal(base_size = 11, base_family = "sans") +
  theme(panel.grid.minor = element_blank(),
        panel.grid.major.x = element_line(colour = "#E5E9ED", linewidth = .35),
        panel.grid.major.y = element_line(colour = "#E5E9ED", linewidth = .35),
        axis.title = element_text(colour = "#26313D"),
        axis.text = element_text(colour = "#3D4650"),
        strip.text = element_text(face = "bold", hjust = 0, size = 11),
        legend.position = "bottom", legend.title = element_blank(),
        legend.box = "vertical", panel.spacing.x = grid::unit(12, "pt"),
        plot.margin = margin(6, 11, 5, 6))

save_figure <- function(plot, name, width = 7.2, height = 3.3) {
  stem <- file.path("revision_figures", name)
  ggsave(paste0(stem, ".png"), plot, device = ragg::agg_png,
         width = width, height = height, dpi = 300, bg = "white")
  ggsave(paste0(stem, ".pdf"), plot, device = cairo_pdf,
         width = width, height = height, bg = "white")
}

fresh <- read.csv("results_fresh_test_revision/analysis/main_table.csv")
performance <- do.call(rbind, lapply(names(benchmark), function(pde) {
  runs <- read_results(pde, "test_runs.csv")
  stopifnot(all(runs$status == "completed"), all(table(runs$group) == 10))
  do.call(rbind, lapply(groups, function(group) {
    fit <- runs[runs$group == group, ]
    error <- if (pde == "heat") fresh$mean[match(group, fresh$group)] else mean(fit$test_relative_l2)
    data.frame(benchmark = unname(benchmark[pde]), group = group, error = error * 100,
               duration = median(fit$wall_seconds) / 60)
  }))
}))

# Both figures use the same configuration order and shared row labels.
ink <- "#182832"
muted <- "#485D68"
rule <- "#DCE5E8"
row <- setNames(c(9.4, 8.4, 7.4, 6, 5, 3.6, 2.6, 1.2, .2), groups)
row_labels <- data.frame(group = groups, row = unname(row),
                         architecture = unname(architecture), optimizer = unname(optimizer))
model_labels <- row_labels[!duplicated(row_labels$architecture), ]
panel_start <- setNames(c(.307, .669), benchmark)
panels <- data.frame(benchmark = unname(benchmark), start = unname(panel_start),
                     colour = unname(study_colours))
separators <- c(6.7, 4.3, 1.9)
figure_theme <- theme_void(base_size = 10, base_family = "sans") +
  theme(plot.margin = margin(8, 8, 5, 8), legend.position = "none")

configuration_layer <- function() {
  list(
    annotate("segment", x = 0, xend = 1, y = separators, yend = separators,
             colour = rule, linewidth = .32),
    geom_text(data = model_labels, aes(x = 0, y = row, label = architecture),
              hjust = 0, fontface = "bold", colour = ink, size = 3.02),
    geom_text(data = row_labels, aes(x = .149, y = row, label = optimizer),
              hjust = 0, colour = muted, size = 2.94)
  )
}

performance$row <- unname(row[performance$group])
performance$start <- unname(panel_start[performance$benchmark])
performance$bar_end <- performance$start + .223 * performance$error / 6
soft_colours <- setNames(c("#A7BEC5", "#D5B4A9"), benchmark)
performance$bar_colour <- unname(study_colours[performance$benchmark])
adam <- optimizer[performance$group] == "Adam"
performance$bar_colour[adam] <- unname(soft_colours[performance$benchmark[adam]])
panels$end <- panels$start + .331
panels$middle <- (panels$start + panels$end) / 2
error_ticks <- merge(panels, data.frame(tick = c(0, 2, 4, 6)))
error_ticks$x <- error_ticks$start + .223 * error_ticks$tick / 6

performance_plot <- ggplot() +
  geom_segment(data = error_ticks, aes(x = x, xend = x, y = -.45, yend = 9.9),
               colour = "#E8EEF0", linewidth = .25) +
  configuration_layer() +
  geom_segment(data = panels, aes(x = start, xend = end, y = 10.83, yend = 10.83, colour = colour),
               linewidth = .85) +
  geom_text(data = panels, aes(x = middle, y = 11.48, label = benchmark),
            colour = ink, fontface = "bold", size = 3.65) +
  geom_text(data = panels, aes(x = start, y = 10.3), label = "Mean test error (%)",
            hjust = 0, colour = muted, size = 2.9) +
  geom_text(data = panels, aes(x = end, y = 10.3), label = "Median time (min)",
            hjust = 1, colour = muted, size = 2.9) +
  geom_rect(data = performance, aes(xmin = start, xmax = bar_end, ymin = row - .26, ymax = row + .26,
                                    fill = bar_colour)) +
  geom_text(data = performance, aes(x = bar_end + .008, y = row, label = sprintf("%.3f", error)),
            hjust = 0, colour = ink, size = 2.77) +
  geom_text(data = performance, aes(x = start + .331, y = row, label = sprintf("%.2f", duration)),
            hjust = 1, colour = ink, size = 2.83) +
  geom_text(data = error_ticks, aes(x = x, y = -.83, label = tick),
            colour = muted, size = 2.65) +
  scale_colour_identity() +
  scale_fill_identity() +
  coord_cartesian(xlim = c(-.003, 1.003), ylim = c(-1.16, 11.95), expand = FALSE, clip = "off") +
  figure_theme
save_figure(performance_plot, "accuracy_cost_benchmarks", width = 7.55, height = 3.48)

attainment <- do.call(rbind, lapply(names(benchmark), function(pde) {
  runs <- read_results(pde, "target_time_runs.csv")
  stopifnot(all(runs$run_status == "completed"), all(table(runs$group, runs$threshold) == 10))
  do.call(rbind, lapply(groups, function(group) {
    do.call(rbind, lapply(c(.06, .045), function(target) {
      fit <- runs[runs$group == group & runs$threshold == target, ]
      times <- fit$wall_seconds[as.logical(fit$event)] / 60
      data.frame(benchmark = unname(benchmark[pde]), group = group,
                 target = if (target == .06) "6.0%" else "4.5%",
                 count = length(times),
                 median_minutes = if (length(times)) median(times) else NA_real_)
    }))
  }))
}))
time_position <- function(minutes, start) {
  start + .276 * (log10(minutes) - log10(.5)) / (log10(200) - log10(.5))
}
attainment$row <- unname(row[attainment$group])
attainment$start <- unname(panel_start[attainment$benchmark])
attainment$x <- time_position(attainment$median_minutes, attainment$start)
attainment$colour <- unname(study_colours[attainment$benchmark])
relaxed <- subset(attainment, target == "6.0%")
strict <- subset(attainment, target == "4.5%")
connected <- merge(relaxed, strict, by = c("benchmark", "group", "row"), suffixes = c("_6", "_45"))
connected <- subset(connected, count_6 > 0 & count_45 > 0)
exceptions <- subset(attainment, count < 10)
exceptions$target_y <- ifelse(exceptions$target == "6.0%", exceptions$row + .28, exceptions$row - .27)
exceptions$target_y[exceptions$count == 0] <- exceptions$row[exceptions$count == 0]
exceptions$label_x <- ifelse(exceptions$count == 0, exceptions$start + .331, exceptions$x)
exceptions$label_vjust <- ifelse(exceptions$target == "6.0%", 0, 1)
time_ticks <- merge(panels, data.frame(tick = c(.5, 2, 10, 50, 200)))
time_ticks$x <- time_position(time_ticks$tick, time_ticks$start)

attainment_plot <- ggplot() +
  configuration_layer() +
  geom_segment(data = time_ticks, aes(x = x, xend = x, y = -.48, yend = 9.84),
               colour = "#E8EEF0", linewidth = .28) +
  geom_segment(data = panels, aes(x = start, xend = end, y = 10.55, yend = 10.55, colour = colour),
               linewidth = .85) +
  geom_text(data = panels, aes(x = middle, y = 11.22, label = benchmark),
            colour = ink, fontface = "bold", size = 3.65) +
  geom_segment(data = connected, aes(x = x_6, xend = x_45, y = row, yend = row),
               colour = "#A9BBC0", linewidth = .68) +
  geom_point(data = subset(relaxed, count > 0), aes(x = x, y = row, colour = colour),
             shape = 21, fill = "white", size = 2.92, stroke = .73) +
  geom_point(data = subset(strict, count > 0), aes(x = x, y = row, colour = colour),
             shape = 18, size = 2.9) +
  geom_text(data = subset(exceptions, count > 0),
            aes(x = label_x, y = target_y, label = paste0(count, "/10"), vjust = label_vjust),
            size = 2.45, colour = ink) +
  geom_text(data = subset(exceptions, count == 0), aes(x = label_x, y = target_y),
            label = "0/10", hjust = 1, size = 2.62, colour = ink, fontface = "bold") +
  geom_text(data = time_ticks, aes(x = x, y = -.88, label = tick),
            colour = muted, size = 2.63) +
  annotate("text", x = .642, y = -1.5, label = "Median time to target (min, log scale)",
           colour = ink, size = 3.05) +
  annotate("point", x = .05, y = -2.41, shape = 21, fill = "white", colour = muted, size = 2.9, stroke = .73) +
  annotate("text", x = .067, y = -2.41, label = "6.0% target", hjust = 0, colour = ink, size = 2.85) +
  annotate("point", x = .24, y = -2.41, shape = 18, colour = muted, size = 2.9) +
  annotate("text", x = .255, y = -2.41, label = "4.5% target", hjust = 0, colour = ink, size = 2.85) +
  annotate("text", x = .43, y = -2.41, label = "Counts shown when fewer than 10 runs attain a target",
           hjust = 0, colour = muted, size = 2.85) +
  scale_colour_identity() +
  coord_cartesian(xlim = c(-.003, 1.003), ylim = c(-2.85, 11.71), expand = FALSE, clip = "off") +
  figure_theme
save_figure(attainment_plot, "target_attainment_benchmarks", width = 7.55, height = 3.86)

interactions <- data.frame(
  experiment = c("Tuned reference (20k)", "Common hybrid rate vs Adam",
                 "Matched rates vs split Adam", "Local tuning vs split Adam",
                 "Hidden normalization removed", "Gate fixed at 0.5",
                 "Long schedule (40k)"),
  stage = c("matched", "matched", "matched", "joint", "raw", "gate", "long"),
  contrast = c("published/full-noflow/hybrid-adam", "common/full-noflow/hybrid-adam",
               "common/full-noflow/hybrid-split", "individual/full-noflow/hybrid-split",
               "individual/full_raw-noflow_raw/hybrid-adam",
               "individual/full_fixed-noflow/hybrid-adam", "long/full-noflow/hybrid-adam")
)
estimates <- do.call(rbind, lapply(names(benchmark), function(pde) {
  do.call(rbind, lapply(seq_len(nrow(interactions)), function(i) {
    experiment <- interactions[i, ]
    result <- fromJSON(file.path("revision_runs", pde,
                                 paste0("evaluation_", experiment$stage, ".json")))
    stat <- result$interactions[[experiment$contrast]]$summary
    stopifnot(stat$n == 10, identical(result$seeds, 292:301))
    data.frame(benchmark = benchmark[pde], experiment = experiment$experiment,
               mean = stat$mean, low = stat$t_ci_low, high = stat$t_ci_high)
  }))
}))
estimates$benchmark <- factor(estimates$benchmark, levels = benchmark)
estimates$experiment <- factor(estimates$experiment, levels = rev(interactions$experiment))
estimates$row <- as.integer(estimates$experiment) +
  ifelse(estimates$benchmark == benchmark["heat"], .14, -.14)
study_shapes <- setNames(c(16, 18), benchmark)

forest <- ggplot(subset(estimates, experiment != "Long schedule (40k)"),
                 aes(mean, row, colour = benchmark, shape = benchmark)) +
  geom_vline(xintercept = 0, linetype = "dashed", linewidth = .45, colour = "#77828E") +
  geom_errorbar(aes(xmin = low, xmax = high), orientation = "y",
                width = .15, linewidth = .55) +
  geom_point(size = 2.5) +
  scale_x_continuous(breaks = c(-1, -.75, -.5, -.25, 0), expand = expansion(mult = .08)) +
  scale_y_continuous(breaks = 2:7, labels = rev(interactions$experiment)[2:7]) +
  scale_colour_manual(values = study_colours) +
  scale_shape_manual(values = study_shapes) +
  labs(x = "Mean log interaction", y = NULL, title = "(a) OFN controls at 20,000 updates") +
  guides(colour = "none", shape = "none") +
  style + theme(panel.grid.major.y = element_blank())

schedule <- subset(estimates, experiment %in% c("Tuned reference (20k)", "Long schedule (40k)"))
schedule$updates <- ifelse(schedule$experiment == "Tuned reference (20k)", 20, 40)
schedule_plot <- ggplot(schedule, aes(updates, mean, colour = benchmark,
                                      shape = benchmark, group = benchmark)) +
  geom_hline(yintercept = 0, linetype = "dashed", linewidth = .45, colour = "#77828E") +
  geom_line(linewidth = .78) +
  geom_errorbar(aes(ymin = low, ymax = high), width = 1.1, linewidth = .55) +
  geom_point(size = 2.7) +
  scale_colour_manual(values = study_colours) +
  scale_shape_manual(values = study_shapes) +
  scale_x_continuous(breaks = c(20, 40), limits = c(16, 44)) +
  scale_y_continuous(breaks = c(-.5, -.25, 0, .25)) +
  labs(x = "Updates (thousands)", y = "Mean log interaction", title = "(b) Longer schedule") +
  style

controls_plot <- (forest + schedule_plot + plot_layout(widths = c(1.6, 1), guides = "collect")) &
  theme(legend.position = "bottom", plot.title = element_text(size = 10, face = "bold"))
save_figure(controls_plot, "flow_optimizer_controls", width = 7.5, height = 3.75)
