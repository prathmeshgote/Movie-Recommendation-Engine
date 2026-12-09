
#!/usr/bin/env python
# coding: utf-8

# Movie Recommendation Engine
# Content-Based Filtering

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load Dataset
df = pd.read_csv("movie_dataset.csv")


# 2. Select Features
features = ["keywords", "cast", "genres", "director"]


# 3. Handle Missing Values
for feature in features:
    df[feature] = df[feature].fillna("")


# 4. Combine Features
def combine_features(row):
    return (
        row["keywords"] + " " +
        row["cast"] + " " +
        row["genres"] + " " +
        row["director"]
    )


df["combined_features"] = df.apply(combine_features, axis=1)


# 5. Create Count Matrix
cv = CountVectorizer()
count_matrix = cv.fit_transform(df["combined_features"])


# 6. Calculate Cosine Similarity
cosine_sim = cosine_similarity(count_matrix)


# 7. Helper Functions

def get_title_from_index(index):
    return df.iloc[index]["title"]


def get_index_from_title(title):
    result = df[
        df["title"].str.strip().str.lower() == title.strip().lower()
    ]

    if result.empty:
        print("Movie not found:", title)
        return None

    # Return DataFrame row position for cosine similarity
    return df.index.get_loc(result.index[0])


# 8. Movie Selected by User
movie_user_likes = "The Avengers"


# 9. Find Movie Index
movie_index = get_index_from_title(movie_user_likes)


# 10. Generate Recommendations
if movie_index is not None:

    similar_movies = list(
        enumerate(cosine_sim[movie_index])
    )

    # Sort by similarity score
    sorted_similar_movies = sorted(
        similar_movies,
        key=lambda x: x[1],
        reverse=True
    )

    # Remove the movie itself
    sorted_similar_movies = sorted_similar_movies[1:]


    # 11. Print Top 5 Recommendations
    print("\nTop 5 similar movies to", movie_user_likes, "are:\n")

    for element in sorted_similar_movies[:5]:
        print(get_title_from_index(element[0]))

else:
    print("Please enter a valid movie title.")
