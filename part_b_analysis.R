################################################################################
# BM04BIM Group project, Part B (Team 18)
# Locked out of homeownership? Predicting mortgage rejection in Maryland
# HMDA data, 2022-2024
#
# Step 1: read the three raw HMDA files and keep the study population
# Step 2: clean the variables and build the modelling dataset
# Step 3: save the clean dataset, a cleaning log and a data dictionary
# Step 4: descriptive analysis
# Step 5: predictive models (train 2022, validate 2023, test 2024)
# Step 6: preferred model, prediction errors and fairness check
#
# Source: FFIEC HMDA Data Browser, state = MD, loan purpose = home purchase,
# construction method = site built, one file per year (2022, 2023, 2024).
# https://ffiec.cfpb.gov/data-browser/
#
# Packages: tidyverse, ranger, xgboost, patchwork
# install.packages(c("tidyverse", "ranger", "xgboost", "patchwork"))
################################################################################

library(tidyverse)
library(ranger)
library(xgboost)
library(patchwork)


################################################################################
# Step 1: raw files and study population
################################################################################

raw_files <- c("2022_construction_methods_1_loan_purposes_1_state_MD.csv",
               "2023_construction_methods_1_loan_purposes_1_state_MD.csv",
               "2024_state_MD_loan_purposes_1_construction_methods_1.csv")
stopifnot(all(file.exists(raw_files)))

# Every column is read as text, because HMDA mixes numbers with codes such as
# "NA" and "Exempt"
hmda_raw <- bind_rows(lapply(raw_files, read_csv,
                             col_types = cols(.default = col_character()),
                             na = character()))

table(hmda_raw$activity_year)   # 2022 = 148,271, 2023 = 113,089, 2024 = 116,150
nrow(hmda_raw)                  # 377,510

# The Data Browser filters must already be applied
stopifnot(all(hmda_raw$state_code == "MD"),
          all(hmda_raw$loan_purpose == "1"),
          all(hmda_raw$construction_method == "1"))

# Filters the Data Browser could not apply, and the target variable
hmda_base <- hmda_raw %>%
  filter(occupancy_type == "1",               # principal residence
         total_units == "1",                  # single unit
         lien_status == "1",                  # first lien
         action_taken %in% c("1", "2", "3"))  # originated, approved not accepted, denied
hmda_base$rejected <- as.integer(hmda_base$action_taken == "3")

table(hmda_base$activity_year, hmda_base$rejected)
nrow(hmda_base)                 # 207,710
saveRDS(hmda_base, "hmda_md_2022_2024_base.rds")

# To start from the saved file instead of the raw CSV files:
# hmda_base <- readRDS("hmda_md_2022_2024_base.rds")


################################################################################
# Step 2: cleaning
################################################################################

cleaning_log <- tibble(step = "Study population (after Step 1)",
                       applications = nrow(hmda_base),
                       rejected = sum(hmda_base$rejected))

log_step <- function(log, step, data) {
  bind_rows(log, tibble(step = step, applications = nrow(data),
                        rejected = sum(data$rejected)))
}

# 2.1 Exact duplicate rows ------------------------------------------------------
# HMDA has no application ID; rows identical on all 100 columns are treated as
# double reports
sum(duplicated(hmda_base))
hmda_clean <- distinct(hmda_base)
cleaning_log <- log_step(cleaning_log, "Exact duplicate rows removed", hmda_clean)

# 2.2 Partially exempt lenders -------------------------------------------------
# Small lenders may report "Exempt" (or code 1111) instead of loan to value,
# debt to income, property value and other fields, so these rows lack the
# information the model needs
exempt_application <- with(hmda_clean,
                           debt_to_income_ratio == "Exempt" |
                             loan_to_value_ratio == "Exempt" |
                             property_value == "Exempt" |
                             submission_of_application == "1111" |
                             `aus-1` == "1111")
sum(exempt_application)
mean(hmda_clean$rejected[exempt_application])   # rejection rate of these rows
hmda_clean <- hmda_clean[!exempt_application, ]
cleaning_log <- log_step(cleaning_log, "Partially exempt reports removed", hmda_clean)

# 2.3 Non-standard loan products --------------------------------------------------
# Reverse mortgages, open-end lines of credit and loans for a business purpose
# are different products from a standard home purchase mortgage (44.9% of them
# are denied), so they are removed
non_standard_product <- with(hmda_clean,
                             reverse_mortgage == "1" |
                               `open-end_line_of_credit` == "1" |
                               business_or_commercial_purpose == "1")
sum(non_standard_product)
mean(hmda_clean$rejected[non_standard_product])
hmda_clean <- hmda_clean[!non_standard_product, ]
cleaning_log <- log_step(cleaning_log, "Non-standard loan products removed", hmda_clean)

# 2.4 Numeric variables ----------------------------------------------------------
# Codes that mean "not available" become NA before conversion
to_number <- function(x) {
  x[x %in% c("NA", "Exempt", "1111", "8888", "9999", "")] <- NA
  as.numeric(x)
}

hmda_clean <- hmda_clean %>%
  mutate(loan_amount = to_number(loan_amount),                  # USD, midpoint of a 10,000 band
         property_value = to_number(property_value),            # USD, midpoint of a 10,000 band
         income = to_number(income),                            # USD thousands per year
         loan_to_value_ratio = to_number(loan_to_value_ratio),  # percent
         loan_term = to_number(loan_term),                      # months
         tract_to_msa_income_percentage = to_number(tract_to_msa_income_percentage),
         tract_minority_population_percent = to_number(tract_minority_population_percent))

# Values that are impossible or clearly misreported become NA
sum(hmda_clean$income <= 0, na.rm = TRUE)                 # zero or negative income
sum(hmda_clean$loan_to_value_ratio > 150, na.rm = TRUE)   # e.g. 999.99
sum(hmda_clean$tract_to_msa_income_percentage == 0, na.rm = TRUE)

hmda_clean <- hmda_clean %>%
  mutate(income = if_else(income <= 0, NA_real_, income),
         loan_to_value_ratio = if_else(loan_to_value_ratio <= 0 | loan_to_value_ratio > 150,
                                       NA_real_, loan_to_value_ratio),
         tract_to_msa_income_percentage = if_else(tract_to_msa_income_percentage == 0,
                                                  NA_real_, tract_to_msa_income_percentage))

# Loan to value can be calculated from loan amount and property value when the
# reported ratio is missing (reported and calculated values differ by less than
# one point at the median). The missing indicator in 2.6 still marks that the
# lender did not report the ratio.
loan_to_value_reported_missing <- is.na(hmda_clean$loan_to_value_ratio)
calculated_loan_to_value <- 100 * hmda_clean$loan_amount / hmda_clean$property_value
fill_from_calculation <- loan_to_value_reported_missing & !is.na(calculated_loan_to_value) &
  calculated_loan_to_value > 0 & calculated_loan_to_value <= 150
sum(fill_from_calculation)
hmda_clean$loan_to_value_ratio[fill_from_calculation] <- calculated_loan_to_value[fill_from_calculation]

# Loan size relative to income (both in USD)
hmda_clean$loan_to_income_ratio <- hmda_clean$loan_amount / (hmda_clean$income * 1000)

# 2.5 Categorical variables -------------------------------------------------------
# Debt to income is reported as bands below 36% and above 49%, and as whole
# percentages from 36 to 49; all values are put into one set of bands
dti_band <- function(x) {
  exact_value <- suppressWarnings(as.numeric(x))
  case_when(x == "<20%" ~ "<20%",
            x == "20%-<30%" ~ "20-30%",
            x == "30%-<36%" ~ "30-36%",
            exact_value >= 36 & exact_value < 40 ~ "36-40%",
            exact_value >= 40 & exact_value < 45 ~ "40-45%",
            exact_value >= 45 & exact_value <= 49 ~ "45-50%",
            x == "50%-60%" ~ "50-60%",
            x == ">60%" ~ ">60%",
            TRUE ~ "Not reported")
}

credit_score_model <- function(code) {
  case_when(code %in% c("1", "2", "3", "4", "11", "12", "13", "14") ~ "FICO based",
            code %in% c("5", "6", "15") ~ "VantageScore",
            code == "7" ~ "More than one model",
            code == "8" ~ "Other model",
            code == "9" ~ "No credit score used",
            TRUE ~ "Not reported")
}

hmda_clean <- hmda_clean %>%
  mutate(
    debt_to_income_band = factor(dti_band(debt_to_income_ratio),
                                 levels = c("<20%", "20-30%", "30-36%", "36-40%", "40-45%",
                                            "45-50%", "50-60%", ">60%", "Not reported")),
    loan_type = factor(recode(loan_type, "1" = "Conventional", "2" = "FHA",
                              "3" = "VA", "4" = "USDA"),
                       levels = c("Conventional", "FHA", "VA", "USDA")),
    loan_term_group = factor(case_when(is.na(loan_term) ~ "Not reported",
                                       loan_term < 360 ~ "Under 30 years",
                                       loan_term == 360 ~ "30 years",
                                       TRUE ~ "Over 30 years"),
                             levels = c("30 years", "Under 30 years", "Over 30 years",
                                        "Not reported")),
    conforming_loan_limit = factor(recode(conforming_loan_limit, "C" = "Conforming",
                                          "NC" = "Above limit", "U" = "Undetermined"),
                                   levels = c("Conforming", "Above limit", "Undetermined")),
    submitted_directly = factor(if_else(submission_of_application == "1", "Yes", "No"),
                                levels = c("Yes", "No")),
    has_co_applicant = factor(if_else(`co-applicant_sex` == "5", "No", "Yes"),
                              levels = c("No", "Yes")),
    credit_score_model = factor(credit_score_model(applicant_credit_score_type),
                                levels = c("FICO based", "VantageScore", "More than one model",
                                           "Other model", "No credit score used",
                                           "Not reported")),
    underwriting_system = factor(recode(`aus-1`, "1" = "Desktop Underwriter",
                                        "2" = "Loan Product Advisor", "3" = "FHA TOTAL Scorecard",
                                        "4" = "USDA GUS", "5" = "Other", "6" = "None used",
                                        "7" = "Internal system"),
                                 levels = c("Desktop Underwriter", "Loan Product Advisor",
                                            "FHA TOTAL Scorecard", "USDA GUS", "Internal system",
                                            "Other", "None used")),
    county = factor(if_else(county_code == "NA", "Not reported", county_code)),
    activity_year = as.integer(activity_year),
    rejected = factor(if_else(rejected == 1, "Rejected", "Approved"),
                      levels = c("Approved", "Rejected")))

# 2.6 Missing values in numeric predictors ---------------------------------------
# Missing values are more common among rejected applications, so rows are kept
# and each gap gets an indicator. Gaps are filled with the 2022 (training year)
# median, so no information from the validation and test years is used.
# loan_amount is never missing, so it gets no indicator
numeric_predictors <- c("income", "property_value", "loan_to_value_ratio",
                        "loan_to_income_ratio", "tract_to_msa_income_percentage")

hmda_clean %>%
  group_by(rejected) %>%
  summarise(across(all_of(numeric_predictors), ~ round(100 * mean(is.na(.x)), 2)))

training_medians <- hmda_clean %>%
  filter(activity_year == 2022) %>%
  summarise(across(all_of(numeric_predictors), ~ median(.x, na.rm = TRUE)))
training_medians

for (variable in numeric_predictors) {
  missing_value <- is.na(hmda_clean[[variable]])
  hmda_clean[[paste0(variable, "_missing")]] <- as.integer(missing_value)
  hmda_clean[[variable]][missing_value] <- training_medians[[variable]]
}
hmda_clean$loan_to_value_ratio_missing <- as.integer(loan_to_value_reported_missing)

# 2.7 Extreme values ---------------------------------------------------------------
# Some reported values are implausible (an income of 400,000 thousand USD, a loan
# 1,985 times income). Money variables are capped at the 1st and 99th percentile
# of the 2022 data; the caps come from the training year only.
capped_variables <- c("income", "loan_amount", "property_value", "loan_to_income_ratio")

capping_limits <- hmda_clean %>%
  filter(activity_year == 2022) %>%
  summarise(across(all_of(capped_variables),
                   list(lower = ~ quantile(.x, 0.01), upper = ~ quantile(.x, 0.99))))
capping_limits

# Effect of capping, reported in Appendix H: values moved and largest value before
capping_effect <- map_dfr(capped_variables, function(variable) {
  values <- hmda_clean[[variable]]
  tibble(variable = variable,
         values_capped = sum(values < capping_limits[[paste0(variable, "_lower")]] |
                               values > capping_limits[[paste0(variable, "_upper")]]),
         share_capped = round(100 * values_capped / length(values), 1),
         largest_before = max(values))
})
capping_effect

for (variable in capped_variables) {
  lower_limit <- capping_limits[[paste0(variable, "_lower")]]
  upper_limit <- capping_limits[[paste0(variable, "_upper")]]
  hmda_clean[[variable]] <- pmin(pmax(hmda_clean[[variable]], lower_limit), upper_limit)
}

# 2.8 Lender features ----------------------------------------------------------------
# Rejection rates differ a lot between lenders (from about 2% to 23% among the
# largest ones), but the lender ID has 745 values. Each lender is described by
# its 2022 application volume and its 2022 rejection rate instead.
#  - 2023 and 2024 applications get the lender's full 2022 rate.
#  - 2022 applications get an out of fold rate: the 2022 data is split into five
#    folds and each row gets the rate from the other four folds, so its own
#    outcome is never used.
# Rates are shrunk towards the overall 2022 rate for lenders with few
# applications (adding 50 pseudo applications at the overall rate), and lenders
# without 2022 applications get the overall rate.
smoothing_weight <- 50
training_rows <- hmda_clean$activity_year == 2022
overall_rate_2022 <- mean(hmda_clean$rejected[training_rows] == "Rejected")

smoothed_rate <- function(rejections, applications) {
  (rejections + smoothing_weight * overall_rate_2022) / (applications + smoothing_weight)
}

lender_stats_2022 <- hmda_clean %>%
  filter(training_rows) %>%
  group_by(lei) %>%
  summarise(lender_applications_2022 = n(),
            lender_rejections_2022 = sum(rejected == "Rejected"), .groups = "drop")

hmda_clean <- hmda_clean %>%
  left_join(lender_stats_2022, by = "lei") %>%
  mutate(lender_applications_2022 = replace_na(lender_applications_2022, 0L),
         lender_rejection_rate = smoothed_rate(replace_na(lender_rejections_2022, 0L),
                                               lender_applications_2022))

set.seed(2026)
fold <- sample(rep(1:5, length.out = sum(training_rows)))
training_data <- hmda_clean[training_rows, c("lei", "rejected")]
out_of_fold_rate <- numeric(sum(training_rows))
for (k in 1:5) {
  fold_stats <- training_data[fold != k, ] %>%
    group_by(lei) %>%
    summarise(applications = n(), rejections = sum(rejected == "Rejected"), .groups = "drop")
  held_out <- training_data[fold == k, ] %>% left_join(fold_stats, by = "lei")
  out_of_fold_rate[fold == k] <- smoothed_rate(replace_na(held_out$rejections, 0L),
                                               replace_na(held_out$applications, 0L))
}
hmda_clean$lender_rejection_rate[training_rows] <- out_of_fold_rate
hmda_clean$lender_log_applications <- log1p(hmda_clean$lender_applications_2022)

# 2.9 Final dataset ----------------------------------------------------------------
# Left out on purpose:
#  - Information only known after the decision (target leakage): interest_rate,
#    rate_spread, total_loan_costs, total_points_and_fees, origination_charges,
#    discount_points, lender_credits, intro_rate_period, purchaser_type,
#    hoepa_status and denial_reason-1 to -4. Preapproval is also left out:
#    denied preapproval requests are reported under action code 7, which the
#    study population excludes, so every remaining preapproval request was
#    approved (0% rejection) and the variable would reveal the outcome
#  - Protected characteristics as predictors: race, ethnicity, sex and age, and
#    tract minority share as a likely proxy for race. They are kept as audit_*
#    columns to check later whether prediction errors differ between groups.
#  - Constant columns after the filters, identifiers (lei is replaced by the
#    lender features in 2.8, census_tract by county and tract income) and
#    fields that are almost always empty

hmda_model_data <- hmda_clean %>%
  transmute(
    activity_year, rejected,
    # applicant and loan
    income, loan_amount, property_value, loan_to_value_ratio, loan_to_income_ratio,
    debt_to_income_band, loan_type, loan_term_group, conforming_loan_limit,
    submitted_directly, has_co_applicant,
    credit_score_model, underwriting_system,
    # lender
    lender_rejection_rate, lender_log_applications,
    # location
    county, tract_to_msa_income_percentage,
    # missing value indicators
    income_missing, property_value_missing,
    loan_to_value_ratio_missing, loan_to_income_ratio_missing,
    tract_to_msa_income_percentage_missing,
    # fairness audit only, not used as predictors
    audit_race = derived_race, audit_ethnicity = derived_ethnicity,
    audit_sex = derived_sex, audit_age = applicant_age,
    audit_tract_minority_percent = tract_minority_population_percent,
    # first denial reason, used only to analyse prediction errors afterwards
    audit_denial_reason = recode(`denial_reason-1`, "1" = "Debt-to-income ratio",
                                 "2" = "Employment history", "3" = "Credit history",
                                 "4" = "Collateral", "5" = "Insufficient cash",
                                 "6" = "Unverifiable information", "7" = "Incomplete application",
                                 "8" = "Mortgage insurance denied", "9" = "Other",
                                 "10" = "Not applicable")) %>%
  droplevels()

cleaning_log <- log_step(cleaning_log, "Final modelling dataset",
                         mutate(hmda_model_data, rejected = as.integer(rejected == "Rejected")))
cleaning_log$rejection_rate_percent <- round(100 * cleaning_log$rejected /
                                               cleaning_log$applications, 2)
cleaning_log

# Checks before saving
stopifnot(!anyNA(select(hmda_model_data, -starts_with("audit_"))),
          nrow(hmda_model_data) == last(cleaning_log$applications))

table(hmda_model_data$activity_year, hmda_model_data$rejected)
round(100 * prop.table(table(hmda_model_data$activity_year, hmda_model_data$rejected), 1), 2)
summary(hmda_model_data)


################################################################################
# Step 3: save the clean dataset, cleaning log and data dictionary
################################################################################

saveRDS(hmda_model_data, "hmda_md_2022_2024_clean.rds")
write_csv(cleaning_log, "cleaning_log.csv")

data_dictionary <- tribble(
  ~variable, ~type, ~description,
  "activity_year", "integer", "Year the application was decided (2022 training, 2023 validation, 2024 test)",
  "rejected", "factor", "Target: Rejected if the application was denied, Approved if originated or approved but not accepted",
  "income", "numeric", "Gross annual income relied on in the decision, USD thousands",
  "loan_amount", "numeric", "Requested loan amount, USD (midpoint of a 10,000 band)",
  "property_value", "numeric", "Value of the property, USD (midpoint of a 10,000 band)",
  "loan_to_value_ratio", "numeric", "Loan amount as a percentage of property value (calculated from loan amount and property value when not reported)",
  "loan_to_income_ratio", "numeric", "Loan amount divided by annual income (derived)",
  "debt_to_income_band", "factor", "Monthly debt payments relative to income, in bands",
  "loan_type", "factor", "Conventional, FHA, VA or USDA loan",
  "loan_term_group", "factor", "Loan term: 30 years, shorter or longer",
  "conforming_loan_limit", "factor", "Whether the loan is within the conforming loan limit",
  "submitted_directly", "factor", "Whether the application was submitted directly to the lender",
  "has_co_applicant", "factor", "Whether there is a co-applicant",
  "credit_score_model", "factor", "Type of credit score used (not the score itself)",
  "underwriting_system", "factor", "First automated underwriting system used",
  "lender_rejection_rate", "numeric", "Lender's 2022 rejection rate, smoothed (out of fold for 2022 rows)",
  "lender_log_applications", "numeric", "Log of 1 + the lender's number of 2022 applications",
  "county", "factor", "Maryland county FIPS code",
  "tract_to_msa_income_percentage", "numeric", "Census tract median family income as a percentage of the area median",
  "*_missing", "0/1", "1 if the value was missing or invalid and filled with the 2022 median",
  "(capping)", "note", "income, loan_amount, property_value and loan_to_income_ratio are capped at the 2022 1st and 99th percentiles",
  "audit_*", "text/numeric", "Race, ethnicity, sex, age and tract minority share (fairness check) and first denial reason (error analysis); never used as predictors"
)
write_csv(data_dictionary, "data_dictionary.csv")


################################################################################
# Step 4: descriptive analysis
################################################################################

# hmda_model_data comes from Step 2; to start here instead:
# hmda_model_data <- readRDS("hmda_md_2022_2024_clean.rds")
is_rejected <- hmda_model_data$rejected == "Rejected"

# Charts use Calibri, the report font, when it is installed
chart_font <- "sans"
if (requireNamespace("systemfonts", quietly = TRUE) &&
    "Calibri" %in% systemfonts::system_fonts()$family) {
  chart_font <- "Calibri"
}
theme_report <- theme_minimal(base_size = 10, base_family = chart_font) +
  theme(plot.title = element_text(face = "bold", size = 10),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank())
colour_main <- "#2a78d6"
colour_accent <- "#e8692e"

# 4.1 Class balance by year -------------------------------------------------------
class_balance <- hmda_model_data %>%
  group_by(activity_year) %>%
  summarise(applications = n(), rejections = sum(rejected == "Rejected"),
            rejection_rate = round(100 * mean(rejected == "Rejected"), 2))
class_balance

# 4.2 Numeric variables by outcome --------------------------------------------------
numeric_summary <- hmda_model_data %>%
  group_by(rejected) %>%
  summarise(across(c(income, loan_amount, property_value, loan_to_value_ratio,
                     loan_to_income_ratio, tract_to_msa_income_percentage, lender_rejection_rate),
                   median)) %>%
  pivot_longer(-rejected) %>%
  pivot_wider(names_from = rejected, values_from = value)
numeric_summary

# 4.3 Rejection rate by the main variables -------------------------------------------
rejection_rate_by <- function(data, variable) {
  data %>%
    group_by(group = .data[[variable]]) %>%
    summarise(applications = n(), rejection_rate = 100 * mean(rejected == "Rejected"),
              .groups = "drop") %>%
    mutate(share_of_applications = 100 * applications / sum(applications))
}

rate_by_dti <- rejection_rate_by(hmda_model_data, "debt_to_income_band")
rate_by_loan_type <- rejection_rate_by(hmda_model_data, "loan_type")
rate_by_co_applicant <- rejection_rate_by(hmda_model_data, "has_co_applicant")
rate_by_underwriting <- rejection_rate_by(hmda_model_data, "underwriting_system")

hmda_model_data <- hmda_model_data %>%
  mutate(loan_to_value_band = cut(loan_to_value_ratio, breaks = c(0, 80, 90, 95, 97, 150),
                                  labels = c("up to 80%", "80-90%", "90-95%", "95-97%", "over 97%"),
                                  include.lowest = TRUE),
         income_band = cut(income, breaks = c(0, 50, 75, 100, 150, Inf),
                           labels = c("under 50", "50-75", "75-100", "100-150", "150+"),
                           right = FALSE),
         lender_rate_band = cut(lender_rejection_rate, breaks = c(0, 0.05, 0.08, 0.12, 0.20, 1),
                                labels = c("under 5%", "5-8%", "8-12%", "12-20%", "20%+")),
         any_value_missing = if_else(income_missing + property_value_missing +
                                       loan_to_value_ratio_missing > 0,
                                     "Missing", "Reported"))
rate_by_ltv <- rejection_rate_by(hmda_model_data, "loan_to_value_band")
rate_by_income <- rejection_rate_by(hmda_model_data, "income_band")
rate_by_lender <- rejection_rate_by(hmda_model_data, "lender_rate_band")
rate_by_missing <- rejection_rate_by(hmda_model_data, "any_value_missing")

list(rate_by_dti, rate_by_ltv, rate_by_income, rate_by_loan_type, rate_by_co_applicant,
     rate_by_underwriting, rate_by_lender, rate_by_missing) %>%
  map(~ mutate(.x, across(where(is.numeric), ~ round(.x, 1))))

# 4.4 Figure H1 (Appendix H): rejection rate by the four strongest patterns ---------------------------
overall_rate <- 100 * mean(is_rejected)

rate_panel <- function(rates, title, x_label, label_size = 2.7) {
  ggplot(rates, aes(x = group, y = rejection_rate)) +
    geom_col(fill = colour_main, width = 0.7) +
    geom_hline(yintercept = overall_rate, linetype = "dashed", colour = "grey40") +
    geom_text(aes(label = sprintf("%.1f%%", rejection_rate)), vjust = -0.4, size = label_size,
              family = chart_font) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
    labs(title = title, x = x_label, y = "Rejection rate (%)") +
    theme_report +
    theme(axis.text.x = element_text(angle = 30, hjust = 1))
}

panel_dti <- rate_panel(rate_by_dti, "a. Debt-to-income band", NULL, label_size = 2.1)
panel_ltv <- rate_panel(rate_by_ltv, "b. Loan-to-value band", NULL)
panel_income <- rate_panel(rate_by_income, "c. Income (USD thousands)", NULL)
panel_lender <- rate_panel(rate_by_lender, "d. Lender's 2022 rejection rate", NULL)

figure_descriptives <- wrap_plots(panel_dti, panel_ltv, panel_income, panel_lender, ncol = 2) +
  plot_annotation(caption = sprintf("Dashed line: overall rejection rate (%.1f%%). All %s applications, 2022-2024.",
                                    overall_rate, format(nrow(hmda_model_data), big.mark = ",")),
                  theme = theme(plot.caption = element_text(family = chart_font, size = 8)))
figure_descriptives
ggsave("figure_h1_single_patterns.png", figure_descriptives, width = 7, height = 4.6,
       dpi = 300, bg = "white")

# 4.5 Figure 1: checks behind the preparation and modelling choices ------------------
# The single-variable patterns above pool 2022-2024 and move to Appendix H. The
# figure in the report checks four things on the data the choices rest on:
#  a. the debt-to-income pattern holds in each year, so it is not a test-year effect
#  b. gaps are far more common among rejections (2022), so rows are kept with 0/1
#     indicators instead of being dropped
#  c. debt-to-income and loan-to-value interact (2022, reported loan-to-value only),
#     which a tree model captures and a linear model does not
#  d. rejection rates by race and sex before modelling (2022), the baseline for
#     the fairness audit in Step 6
training_data <- filter(hmda_model_data, activity_year == 2022)
colour_years <- c("2022" = "#a9c8ef", "2023" = "#5f9be3", "2024" = colour_main)

dti_by_year <- hmda_model_data %>%
  group_by(debt_to_income_band, year = factor(activity_year)) %>%
  summarise(rejection_rate = 100 * mean(rejected == "Rejected"), .groups = "drop")
dti_by_year %>% mutate(rejection_rate = round(rejection_rate, 1)) %>%
  pivot_wider(names_from = year, values_from = rejection_rate)

panel_years <- ggplot(dti_by_year, aes(debt_to_income_band, rejection_rate, fill = year)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  scale_fill_manual(values = colour_years, name = NULL) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(title = "a. Debt-to-income by year: stable above 50%", x = NULL, y = "Rejection rate (%)") +
  theme_report +
  theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = c(0.15, 0.8),
        legend.key.size = unit(0.3, "cm"))

missing_by_outcome <- training_data %>%
  mutate(dti_not_reported = as.integer(debt_to_income_band == "Not reported")) %>%
  group_by(rejected) %>%
  summarise(Income = mean(income_missing), `Property value` = mean(property_value_missing),
            `Loan-to-value` = mean(loan_to_value_ratio_missing),
            `Loan-to-income` = mean(loan_to_income_ratio_missing),
            `Debt-to-income` = mean(dti_not_reported)) %>%
  pivot_longer(-rejected, names_to = "variable", values_to = "missing_share") %>%
  mutate(missing_share = 100 * missing_share,
         variable = fct_reorder(variable, missing_share, .fun = max))
missing_by_outcome %>% mutate(missing_share = round(missing_share, 2)) %>%
  pivot_wider(names_from = rejected, values_from = missing_share)

panel_missing <- ggplot(missing_by_outcome, aes(missing_share, variable, fill = rejected)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  geom_text(aes(label = sprintf("%.1f%%", missing_share)), position = position_dodge(width = 0.8),
            hjust = -0.15, size = 2.3, family = chart_font) +
  scale_fill_manual(values = c(Approved = "grey70", Rejected = colour_accent), name = NULL) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.25))) +
  labs(title = "b. Share missing: gaps signal rejection (2022)", x = "Missing (%)", y = NULL) +
  theme_report +
  theme(panel.grid.major.y = element_blank(), panel.grid.major.x = element_line(colour = "grey92"),
        legend.position = c(0.82, 0.2), legend.key.size = unit(0.3, "cm"))

interaction_rates <- training_data %>%
  filter(loan_to_value_ratio_missing == 0, debt_to_income_band != "Not reported") %>%
  mutate(dti_group = fct_collapse(droplevels(debt_to_income_band),
                                  "under 36%" = c("<20%", "20-30%", "30-36%"),
                                  "36-50%" = c("36-40%", "40-45%", "45-50%")),
         ltv_group = cut(loan_to_value_ratio, breaks = c(-Inf, 80, 90, 95, 97, Inf),
                         labels = c("up to 80%", "80-90%", "90-95%", "95-97%", "over 97%"))) %>%
  group_by(dti_group, ltv_group) %>%
  summarise(applications = n(), rejection_rate = 100 * mean(rejected == "Rejected"),
            .groups = "drop")
interaction_rates

panel_interaction <- ggplot(interaction_rates, aes(ltv_group, dti_group, fill = rejection_rate)) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.0f%%", rejection_rate),
                colour = rejection_rate > 45), size = 2.6, family = chart_font) +
  scale_colour_manual(values = c(`FALSE` = "grey15", `TRUE` = "white"), guide = "none") +
  scale_fill_gradient(low = "#eef4fc", high = "#123f78", name = NULL, guide = "none") +
  labs(title = "c. Debt-to-income x loan-to-value (2022)", x = "Loan-to-value",
       y = "Debt-to-income") +
  theme_report +
  theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 30, hjust = 1))

group_rates <- bind_rows(
  training_data %>% filter(audit_race %in% c("White", "Black or African American", "Asian",
                                             "Race Not Available")) %>%
    group_by(group = recode(audit_race, "Black or African American" = "Black",
                            "Race Not Available" = "Race not available")) %>%
    summarise(rejection_rate = 100 * mean(rejected == "Rejected"), applications = n()) %>%
    mutate(type = "Race"),
  training_data %>% filter(audit_sex %in% c("Female", "Male", "Joint")) %>%
    group_by(group = audit_sex) %>%
    summarise(rejection_rate = 100 * mean(rejected == "Rejected"), applications = n()) %>%
    mutate(type = "Sex")) %>%
  mutate(group = fct_reorder(group, rejection_rate))
group_rates

panel_groups <- ggplot(group_rates, aes(rejection_rate, group)) +
  geom_col(fill = "grey55", width = 0.7) +
  geom_vline(xintercept = 100 * mean(training_data$rejected == "Rejected"),
             linetype = "dashed", colour = "grey30") +
  geom_text(aes(label = sprintf("%.1f%%", rejection_rate)), hjust = -0.15, size = 2.3,
            family = chart_font) +
  facet_grid(type ~ ., scales = "free_y", space = "free_y") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.2))) +
  labs(title = "d. Rejection rate by group, audit only (2022)", x = "Rejection rate (%)", y = NULL) +
  theme_report +
  theme(panel.grid.major.y = element_blank(), panel.grid.major.x = element_line(colour = "grey92"),
        strip.text.y = element_text(angle = 0, face = "bold"))

figure_checks <- wrap_plots(panel_years, panel_missing, panel_interaction, panel_groups, ncol = 2)
figure_checks
ggsave("figure_1_descriptive_checks.png", figure_checks, width = 7.6, height = 4.4,
       dpi = 300, bg = "white")



################################################################################
# Step 5: predictive modelling
################################################################################

# 5.1 Feature sets and time-based split ---------------------------------------------
# Applicant model: the applicant's finances, the loan and the location, which a
# counsellor can know before the client applies.
# Full model: adds the lender's track record and how the application was
# handled (only known once the application is with a lender).
applicant_predictors <- c("income", "loan_amount", "property_value", "loan_to_value_ratio",
                          "loan_to_income_ratio", "debt_to_income_band", "loan_type",
                          "loan_term_group", "conforming_loan_limit", "has_co_applicant",
                          "county", "tract_to_msa_income_percentage")
full_predictors <- c(applicant_predictors,
                     "income_missing", "property_value_missing", "loan_to_value_ratio_missing",
                     "loan_to_income_ratio_missing", "tract_to_msa_income_percentage_missing",
                     "submitted_directly", "credit_score_model", "underwriting_system",
                     "lender_rejection_rate", "lender_log_applications")
feature_sets <- list(applicant = applicant_predictors, full = full_predictors)

training_data   <- filter(hmda_model_data, activity_year == 2022)
validation_data <- filter(hmda_model_data, activity_year == 2023)
test_data       <- filter(hmda_model_data, activity_year == 2024)
actual_validation <- as.integer(validation_data$rejected == "Rejected")
actual_test       <- as.integer(test_data$rejected == "Rejected")

# 5.2 Performance measures ------------------------------------------------------------
# PR-AUC (average precision) suits a rare positive class; ROC-AUC is reported too
pr_auc <- function(probability, actual) {
  ranked_actual <- actual[order(probability, decreasing = TRUE)]
  precision_at_rank <- cumsum(ranked_actual) / seq_along(ranked_actual)
  sum(precision_at_rank[ranked_actual == 1]) / sum(ranked_actual)
}

roc_auc <- function(probability, actual) {
  ranks <- rank(probability)
  positives <- sum(actual == 1)
  negatives <- sum(actual == 0)
  (sum(ranks[actual == 1]) - positives * (positives + 1) / 2) / (positives * negatives)
}

# Cost of errors for the counselling organisation: missing an applicant who will
# be rejected costs four times as much as counselling one who did not need it
cost_false_negative <- 4
cost_false_positive <- 1

classification_results <- function(probability, actual, threshold) {
  flagged <- probability >= threshold
  true_positives <- sum(flagged & actual == 1)
  false_positives <- sum(flagged & actual == 0)
  false_negatives <- sum(!flagged & actual == 1)
  tibble(threshold = threshold,
         flagged_share = mean(flagged),
         precision = true_positives / max(1, true_positives + false_positives),
         recall = true_positives / sum(actual == 1),
         true_positives, false_positives, false_negatives,
         cost_per_1000 = 1000 * (cost_false_negative * false_negatives +
                                   cost_false_positive * false_positives) / length(actual))
}

best_threshold <- function(probability, actual) {
  candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
  costs <- map_dbl(candidate_thresholds,
                   ~ classification_results(probability, actual, .x)$cost_per_1000)
  candidate_thresholds[which.min(costs)]
}

# 5.3 Logistic regression ----------------------------------------------------------------
# Money variables and the loan-to-income ratio enter on the log scale
logistic_formula <- function(predictors) {
  terms <- predictors %>%
    recode(income = "log(income)", loan_amount = "log(loan_amount)",
           property_value = "log(property_value)", loan_to_income_ratio = "log(loan_to_income_ratio)")
  as.formula(paste("rejected ~", paste(terms, collapse = " + ")))
}

fit_logistic <- function(predictors, data) {
  glm(logistic_formula(predictors), data = data, family = binomial)
}

# 5.4 Random forest -------------------------------------------------------------------------
random_forest_grid <- expand_grid(mtry = c(3, 5, 8), min_node_size = c(25, 100))

fit_random_forest <- function(predictors, data, mtry, min_node_size) {
  ranger(rejected ~ ., data = data[, c("rejected", predictors)], probability = TRUE,
         num.trees = 300, mtry = min(mtry, length(predictors)), min.node.size = min_node_size,
         importance = "impurity", seed = 2026)
}

predict_random_forest <- function(model, data) {
  predict(model, data = data)$predictions[, "Rejected"]
}

# 5.5 XGBoost ----------------------------------------------------------------------------------
# Factors are one-hot encoded with the same columns in every year
xgboost_matrix <- function(predictors, data) {
  model.matrix(as.formula(paste("~", paste(predictors, collapse = " + "))), data = data)[, -1]
}

xgboost_grid <- expand_grid(max_depth = c(3, 5, 7), rounds = c(100, 200, 400, 600))

fit_xgboost <- function(predictors, data, max_depth, rounds) {
  set.seed(2026)
  xgb.train(params = list(objective = "binary:logistic", eta = 0.05, max_depth = max_depth,
                          min_child_weight = 5, subsample = 0.8, colsample_bytree = 0.8,
                          nthread = 2),
            data = xgb.DMatrix(xgboost_matrix(predictors, data),
                               label = as.integer(data$rejected == "Rejected")),
            nrounds = rounds, verbose = 0)
}

predict_xgboost <- function(model, predictors, data, rounds = NULL) {
  new_data <- xgb.DMatrix(xgboost_matrix(predictors, data))
  if (is.null(rounds)) return(predict(model, new_data))
  predict(model, new_data, iterationrange = c(1, rounds))
}

# 5.6 Tune on 2023 and compare -----------------------------------------------------------
# Each model is trained on 2022. Settings and the threshold are chosen on 2023.
# 2024 is used once, for the final comparison.
model_results <- list()
test_probabilities <- list()
tuning_log <- list()

for (feature_set in names(feature_sets)) {
  predictors <- feature_sets[[feature_set]]

  # Logistic regression (no settings to tune)
  logistic_model <- fit_logistic(predictors, training_data)
  validation_probability <- predict(logistic_model, validation_data, type = "response")
  threshold <- best_threshold(validation_probability, actual_validation)
  test_probability <- predict(logistic_model, test_data, type = "response")
  model_results[[paste("Logistic regression", feature_set)]] <- list(
    model = logistic_model, threshold = threshold,
    validation_pr_auc = pr_auc(validation_probability, actual_validation))
  test_probabilities[[paste("Logistic regression", feature_set)]] <- test_probability

  # Random forest
  forest_tuning <- random_forest_grid %>%
    mutate(validation_pr_auc = map2_dbl(mtry, min_node_size, function(m, n) {
      forest <- fit_random_forest(predictors, training_data, m, n)
      pr_auc(predict_random_forest(forest, validation_data), actual_validation)
    }))
  tuning_log[[paste("Random forest", feature_set)]] <- forest_tuning
  best_forest_settings <- slice_max(forest_tuning, validation_pr_auc, n = 1, with_ties = FALSE)
  forest_model <- fit_random_forest(predictors, training_data,
                                    best_forest_settings$mtry, best_forest_settings$min_node_size)
  validation_probability <- predict_random_forest(forest_model, validation_data)
  model_results[[paste("Random forest", feature_set)]] <- list(
    model = forest_model, settings = best_forest_settings,
    threshold = best_threshold(validation_probability, actual_validation),
    validation_pr_auc = pr_auc(validation_probability, actual_validation))
  test_probabilities[[paste("Random forest", feature_set)]] <- predict_random_forest(forest_model, test_data)

  # XGBoost: one model per depth, evaluated after different numbers of rounds
  xgboost_tuning <- map_dfr(unique(xgboost_grid$max_depth), function(depth) {
    booster <- fit_xgboost(predictors, training_data, depth, max(xgboost_grid$rounds))
    tibble(max_depth = depth, rounds = unique(xgboost_grid$rounds)) %>%
      mutate(validation_pr_auc = map_dbl(rounds, ~ pr_auc(
        predict_xgboost(booster, predictors, validation_data, .x), actual_validation)))
  })
  tuning_log[[paste("XGBoost", feature_set)]] <- xgboost_tuning
  best_xgboost_settings <- slice_max(xgboost_tuning, validation_pr_auc, n = 1, with_ties = FALSE)
  xgboost_model <- fit_xgboost(predictors, training_data,
                               best_xgboost_settings$max_depth, best_xgboost_settings$rounds)
  validation_probability <- predict_xgboost(xgboost_model, predictors, validation_data)
  model_results[[paste("XGBoost", feature_set)]] <- list(
    model = xgboost_model, settings = best_xgboost_settings,
    threshold = best_threshold(validation_probability, actual_validation),
    validation_pr_auc = pr_auc(validation_probability, actual_validation))
  test_probabilities[[paste("XGBoost", feature_set)]] <- predict_xgboost(xgboost_model, predictors,
                                                                         test_data)
}
tuning_log

# 5.7 Baselines ------------------------------------------------------------------------------
# 1. Flag nobody (everyone is expected to be approved)
# 2. Rule of thumb: flag a debt-to-income ratio of 50% or more, or not reported
rule_of_thumb <- function(data) {
  as.numeric(data$debt_to_income_band %in% c("50-60%", ">60%", "Not reported"))
}
test_probabilities[["Baseline: flag nobody"]] <- rep(0, nrow(test_data))
test_probabilities[["Baseline: DTI rule"]] <- rule_of_thumb(test_data)
model_results[["Baseline: flag nobody"]] <- list(threshold = 0.5)
model_results[["Baseline: DTI rule"]] <- list(threshold = 0.5)

# 5.8 Test results (2024) -------------------------------------------------------------------
test_comparison <- imap_dfr(test_probabilities, function(probability, model_name) {
  classification_results(probability, actual_test, model_results[[model_name]]$threshold) %>%
    mutate(model = model_name,
           validation_pr_auc = if (is.null(model_results[[model_name]]$validation_pr_auc)) NA_real_
                               else model_results[[model_name]]$validation_pr_auc,
           test_pr_auc = pr_auc(probability, actual_test),
           test_roc_auc = roc_auc(probability, actual_test),
           .before = 1)
})
test_comparison %>%
  mutate(across(where(is.double), ~ round(.x, 3))) %>%
  print(width = Inf)

write_csv(test_comparison, "model_comparison_2024.csv")


################################################################################
# Step 6: preferred model, prediction errors and fairness check
################################################################################

# 6.1 Preferred model ---------------------------------------------------------------------
# Chosen on the 2023 validation data, where XGBoost has the highest PR-AUC;
# on 2024 it ties with the random forest on PR-AUC and has the best ROC-AUC
# and the lowest error cost
preferred_model_name <- "XGBoost full"
preferred_model <- model_results[[preferred_model_name]]$model
preferred_threshold <- model_results[[preferred_model_name]]$threshold
test_data$probability <- test_probabilities[[preferred_model_name]]
test_data$flagged <- test_data$probability >= preferred_threshold
test_data$outcome <- case_when(test_data$flagged & actual_test == 1 ~ "True positive",
                               test_data$flagged & actual_test == 0 ~ "False positive",
                               !test_data$flagged & actual_test == 1 ~ "False negative",
                               TRUE ~ "True negative")
table(test_data$outcome)

# 6.2 Threshold under other cost ratios and fixed counselling capacity --------------------
validation_probability_preferred <- predict_xgboost(preferred_model, full_predictors, validation_data)
cost_sensitivity <- map_dfr(c(2, 4, 8), function(ratio) {
  candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
  validation_cost <- map_dbl(candidate_thresholds, function(t) {
    flagged <- validation_probability_preferred >= t
    ratio * sum(!flagged & actual_validation == 1) + sum(flagged & actual_validation == 0)
  })
  chosen <- candidate_thresholds[which.min(validation_cost)]
  classification_results(test_data$probability, actual_test, chosen) %>%
    mutate(cost_ratio = ratio, .before = 1) %>%
    select(cost_ratio, threshold, flagged_share, precision, recall)
})
cost_sensitivity

capacity_table <- map_dfr(c(0.05, 0.10, 0.20, 0.30), function(share) {
  cut_off <- quantile(test_data$probability, 1 - share)
  classification_results(test_data$probability, actual_test, cut_off) %>%
    mutate(capacity = share, .before = 1) %>%
    select(capacity, flagged_share, precision, recall)
})
capacity_table

# 6.3 Who is misclassified -----------------------------------------------------------------
# Denial reasons of rejected applicants the model found (true positives) and missed
# (false negatives). The reason is only used here, never as a predictor.
denial_reason_by_outcome <- test_data %>%
  filter(rejected == "Rejected") %>%
  count(outcome, audit_denial_reason) %>%
  group_by(outcome) %>%
  mutate(share = round(100 * n / sum(n), 1)) %>%
  select(-n) %>%
  pivot_wider(names_from = outcome, values_from = share, values_fill = 0) %>%
  arrange(desc(`False negative`))
denial_reason_by_outcome

# Profile of each outcome group
outcome_profile <- test_data %>%
  group_by(outcome) %>%
  summarise(applications = n(),
            median_income = median(income),
            median_loan_to_value = median(loan_to_value_ratio),
            share_dti_50_plus = round(100 * mean(debt_to_income_band %in% c("50-60%", ">60%", "Not reported")), 1),
            share_fha = round(100 * mean(loan_type == "FHA"), 1),
            share_no_underwriting_system = round(100 * mean(underwriting_system == "None used"), 1),
            median_lender_rate = round(100 * median(lender_rejection_rate), 1))
outcome_profile

# 6.4 Fairness check: errors by race and sex (audit columns only) --------------------------
group_error_rates <- function(data, group_variable) {
  data %>%
    group_by(group = .data[[group_variable]]) %>%
    summarise(applications = n(),
              rejection_rate = round(100 * mean(rejected == "Rejected"), 1),
              flagged_share = round(100 * mean(flagged), 1),
              recall = round(100 * sum(flagged & rejected == "Rejected") / sum(rejected == "Rejected"), 1),
              false_positive_rate = round(100 * sum(flagged & rejected == "Approved") /
                                            sum(rejected == "Approved"), 1),
              .groups = "drop") %>%
    filter(applications >= 500) %>%
    arrange(desc(applications))
}
fairness_by_race <- group_error_rates(test_data, "audit_race")
fairness_by_sex <- group_error_rates(test_data, "audit_sex")
fairness_by_race
fairness_by_sex

# 6.5 Most important variables -----------------------------------------------------------------
# Gain importance, summed over the dummy columns of each original variable
importance_by_variable <- xgb.importance(model = preferred_model) %>%
  as_tibble() %>%
  mutate(variable = map_chr(Feature, function(column) {
    matches <- full_predictors[startsWith(column, full_predictors)]
    matches[which.max(nchar(matches))]
  })) %>%
  group_by(variable) %>%
  summarise(gain = sum(Gain)) %>%
  arrange(desc(gain)) %>%
  mutate(gain_share = round(100 * gain / sum(gain), 1))
importance_by_variable

# 6.6 Robustness: refit on 2022 and 2023 together, test on 2024 --------------------------------
preferred_settings <- model_results[[preferred_model_name]]$settings
refit_model <- fit_xgboost(full_predictors, bind_rows(training_data, validation_data),
                           preferred_settings$max_depth, preferred_settings$rounds)
refit_pr_auc <- pr_auc(predict_xgboost(refit_model, full_predictors, test_data), actual_test)
round(c(trained_on_2022 = pr_auc(test_data$probability, actual_test),
        trained_on_2022_2023 = refit_pr_auc), 3)

# 6.7 Figure 2: precision-recall curves and rejections found per share flagged ----------------
curve_points <- function(probability, actual, model_name) {
  ranked_actual <- actual[order(probability, decreasing = TRUE)]
  true_positives <- cumsum(ranked_actual)
  tibble(model = model_name,
         share_flagged = seq_along(ranked_actual) / length(ranked_actual),
         precision = true_positives / seq_along(ranked_actual),
         recall = true_positives / sum(ranked_actual)) %>%
    slice(unique(round(seq(1, n(), length.out = 600))))
}

model_names <- c("Logistic regression applicant", "Random forest applicant", "XGBoost applicant",
                 "Logistic regression full", "Random forest full", "XGBoost full")
curves <- map_dfr(model_names, ~ curve_points(test_probabilities[[.x]], actual_test, .x)) %>%
  mutate(algorithm = str_remove(model, " (applicant|full)$"),
         feature_set = if_else(str_ends(model, "full"), "Full", "Applicant"))
rule_point <- filter(test_comparison, model == "Baseline: DTI rule")
preferred_point <- filter(test_comparison, model == preferred_model_name)

panel_pr <- ggplot(curves, aes(x = recall, y = precision, colour = algorithm, linetype = feature_set)) +
  geom_line(linewidth = 0.6) +
  geom_hline(yintercept = mean(actual_test), colour = "grey50", linetype = "dotted") +
  geom_point(data = rule_point, aes(x = recall, y = precision), inherit.aes = FALSE,
             shape = 4, size = 2.5, stroke = 1) +
  annotate("text", x = rule_point$recall, y = rule_point$precision - 0.06, label = "DTI rule",
           size = 2.7, family = chart_font) +
  geom_point(data = preferred_point, aes(x = recall, y = precision), inherit.aes = FALSE,
             colour = colour_accent, size = 2.5) +
  scale_colour_manual(values = c("Logistic regression" = "grey45", "Random forest" = "#5bb36a",
                                 "XGBoost" = colour_main)) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(title = "a. Precision-recall curves (2024 test data)", x = "Recall (share of rejections found)",
       y = "Precision", colour = NULL, linetype = NULL) +
  theme_report + theme(legend.position = "bottom", legend.box = "vertical",
                       legend.margin = margin(0, 0, 0, 0))

gains <- curves %>% filter(algorithm == "XGBoost", share_flagged <= 0.5)
panel_gains <- ggplot(gains, aes(x = share_flagged, y = recall, linetype = feature_set)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey60", linetype = "dotted") +
  geom_line(colour = colour_main, linewidth = 0.7) +
  geom_point(data = preferred_point, aes(x = flagged_share, y = recall), inherit.aes = FALSE,
             colour = colour_accent, size = 2.5) +
  annotate("text", x = preferred_point$flagged_share + 0.04, y = preferred_point$recall - 0.12,
           hjust = 0, size = 2.7, family = chart_font,
           label = sprintf("threshold %.2f: %.0f%% flagged,\n%.0f%% of rejections found",
                           preferred_point$threshold, 100 * preferred_point$flagged_share,
                           100 * preferred_point$recall)) +
  scale_x_continuous(labels = scales::percent) +
  scale_y_continuous(labels = scales::percent) +
  coord_cartesian(xlim = c(0, 0.5), ylim = c(0, 1)) +
  labs(title = "b. XGBoost: rejections found by share flagged", x = "Share of applicants flagged",
       y = "Share of rejections found", linetype = NULL) +
  theme_report + theme(legend.position = "bottom")

figure_models <- panel_pr + panel_gains
figure_models
ggsave("figure_2_model_performance.png", figure_models, width = 7, height = 3.6,
       dpi = 300, bg = "white")
