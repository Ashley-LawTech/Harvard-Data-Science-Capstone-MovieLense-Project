###############################################
# MovieLens Project - Prediction Script
# Author: Ashley Humphrey
# Dataset: MovieLens 1M
###############################################

# Load libraries
library(tidyverse)
library(caret)

# ================================
# Load MovieLens 1M dataset
# ================================

dl <- "ml-1m.zip"

if(!file.exists(dl)){
  download.file("https://files.grouplens.org/datasets/movielens/ml-1m.zip", dl)
}

if(!dir.exists("ml-1m")){
  unzip(dl)
}

# Read ratings
ratings <- readLines("ml-1m/ratings.dat") %>%
  str_split(fixed("::"), simplify = TRUE) %>%
  as.data.frame(stringsAsFactors = FALSE)

colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")

ratings <- ratings %>%
  mutate(
    userId = as.integer(userId),
    movieId = as.integer(movieId),
    rating = as.numeric(rating),
    timestamp = as.integer(timestamp)
  )

# Read movies
movies <- readLines("ml-1m/movies.dat") %>%
  str_split(fixed("::"), simplify = TRUE) %>%
  as.data.frame(stringsAsFactors = FALSE)

colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>% mutate(movieId = as.integer(movieId))

# Join ratings & movies
movielens <- left_join(ratings, movies, by = "movieId")


# ================================
# Create edx and final_holdout_test
# ================================

set.seed(1, sample.kind="Rounding")
test_index <- createDataPartition(movielens$rating, p = 0.1, list = FALSE)

edx <- movielens[-test_index,]
temp <- movielens[test_index,]

final_holdout_test <- temp %>%
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)


# ================================
# RMSE function
# ================================
RMSE <- function(true_ratings, predicted_ratings){
  sqrt(mean((true_ratings - predicted_ratings)^2))
}


# ================================
# Create training/validation split
# ================================

set.seed(1, sample.kind="Rounding")
test_index <- createDataPartition(edx$rating, p = 0.2, list = FALSE)

train_set <- edx[-test_index,]
temp <- edx[test_index,]

validation_set <- temp %>%
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

removed <- anti_join(temp, validation_set)
train_set <- rbind(train_set, removed)


# ================================
# Model 1: Naive Mean
# ================================
mu <- mean(train_set$rating)
model_1_rmse <- RMSE(validation_set$rating, mu)


# ================================
# Model 2: Movie Effects
# ================================
movie_avgs <- train_set %>%
  group_by(movieId) %>%
  summarize(b_i = mean(rating - mu))

predicted_ratings <- validation_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  mutate(pred = mu + b_i) %>%
  pull(pred)

model_2_rmse <- RMSE(validation_set$rating, predicted_ratings)


# ================================
# Model 3: Movie + User Effects
# ================================
user_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = mean(rating - mu - b_i))

predicted_ratings <- validation_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

model_3_rmse <- RMSE(validation_set$rating, predicted_ratings)


# ================================
# Model 4: Regularized Effects
# ================================
lambda <- 5

b_i <- train_set %>%
  group_by(movieId) %>%
  summarize(b_i = sum(rating - mu) / (n() + lambda))

b_u <- train_set %>%
  left_join(b_i, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = sum(rating - mu - b_i) / (n() + lambda))

predicted_ratings <- validation_set %>%
  left_join(b_i, by = "movieId") %>%
  left_join(b_u, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

model_4_rmse <- RMSE(validation_set$rating, predicted_ratings)


# ================================
# Final Model (trained on full edx)
# ================================

mu_final <- mean(edx$rating)

b_i_final <- edx %>%
  group_by(movieId) %>%
  summarize(b_i = sum(rating - mu_final) / (n() + lambda))

b_u_final <- edx %>%
  left_join(b_i_final, by = "movieId") %>%
  group_by(userId) %>%
  summarize(b_u = sum(rating - mu_final - b_i) / (n() + lambda))

final_predictions <- final_holdout_test %>%
  left_join(b_i_final, by = "movieId") %>%
  left_join(b_u_final, by = "userId") %>%
  mutate(
    b_i = ifelse(is.na(b_i), 0, b_i),
    b_u = ifelse(is.na(b_u), 0, b_u),
    pred = mu_final + b_i + b_u
  ) %>%
  pull(pred)

final_rmse <- RMSE(final_holdout_test$rating, final_predictions)


# ================================
# Print Results
# ================================
cat("Final RMSE on holdout test set:", final_rmse, "\n")
