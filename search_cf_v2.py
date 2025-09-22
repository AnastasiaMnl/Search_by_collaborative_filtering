import pandas as pd
import numpy as np
import scipy

#Users with the same interest 
df1 = pd.read_csv('wsRatings_utype.csv')

#Get ratings only
ratings = df1.iloc[:, 2:].fillna(0)

activeUser = "u1"

#Set active user index
activeUserIndex = list(df1[df1['user_id']==activeUser].index.values)[0]

#Get active user type
userType = df1.loc[df1['user_id'] == activeUser, 'utype'].values[0]

df = df1[df1['utype'] == userType]

# Display the result
print(df)

#used to find neighbours
threshold = 0.05

#Ratings noramlization
def normalization(df):
    #Calculate the mean rating for each user
    df['user_avg'] = df.mean(axis=1, skipna=True)

    ws_columns = [col for col in df.columns if col.startswith('ws')]  # list of ws columns, ignore user_avg column
    df_normalized = df[ws_columns].sub(df['user_avg'], axis=0) #Normalize df
    df_normalized = df_normalized.fillna(0)

    #Output: show a sample and save
    print("\nSample of normalized ratings:")
    print(df_normalized.head())

    return df_normalized

#Computing similarity using Pearson correlation
def similarity_pearson(x,y):
    if np.std(x) == 0 or np.std(y) == 0:
        return 0 
    # Calculate Pearson correlation coefficient
    corr, _ = scipy.stats.pearsonr(x, y)
    return corr

def neighbours(sim,threshold):
    return sim[sim>= threshold].index.tolist()

#Predict ratings according to similar user's ratings (neighbours)
def rate_item(activeUserIndex, ratings, neighbours_ratings, neighbours_sililarity):
    activeUserMeanRate = ratings.iloc[activeUserIndex, :].mean() #calc active user mean rate
    rating = np.dot(neighbours_sililarity,neighbours_ratings) + activeUserMeanRate #compute predicted ratings

    return pd.DataFrame([rating], columns=neighbours_ratings.columns)

#--------------------------------------------------------------------------------------------------------------------------

#normalize ratings
df_normalized = normalization(ratings)

#compute similarity matrix
ratings_0 = ratings.fillna(0)
similarity_matrix = np.array([
    similarity_pearson(ratings_0.iloc[i, :], ratings_0.iloc[j, :])
    for i in range(len(ratings_0))
    for j in range(len(ratings_0))
])

# Reshape to square matrix and create DataFrame
similarity_dataframe = pd.DataFrame(
    data=similarity_matrix.reshape(len(ratings), len(ratings)),
    index=ratings.index,
    columns=ratings.index
)

print("\nSample of similarity matrix:")
print(similarity_dataframe.head())

# Get similarity row of active user, drop his own similarity
similarities_of_active_user = similarity_dataframe.drop(columns=activeUserIndex).iloc[activeUserIndex]
print ('\nSimilaritiy of active user', similarities_of_active_user)

# Find neighbors (similar users)
similar_neighbours= neighbours(similarities_of_active_user, threshold)
print('\nSimilar users to our Active user:\n', similar_neighbours)

#Find ratings of Active user 
ratingsOfActiveUser = ratings.loc[[activeUserIndex]]
zero_ratings = ratingsOfActiveUser.loc[:, ratingsOfActiveUser.eq(0).any()]
#print(zero_ratings)

#Find similarities of neighbors
neighbours_sililarity = similarity_dataframe.loc[similar_neighbours, activeUserIndex]
print("\nSimilarities of neighbors:\n", neighbours_sililarity)

# Find neighbors' ratings for zero-rated items
neighbours_ratings = df_normalized.loc[similar_neighbours, zero_ratings.columns]
print('\n Neighbours Ratings: \n', neighbours_ratings)

#Predict rating of unrated items by active user
rated_items = rate_item(activeUserIndex, ratings, neighbours_ratings, neighbours_sililarity)
print('\nRate Items: \n', rated_items)

#Switch columns to rows for sorting
rated_items_sorted = rated_items.T.sort_values(by=0, ascending=False).T
#print('\nSorted rated items:\n', rated_items_sorted)

# Get top item (highest predicted rating)
top_item_name = rated_items_sorted.columns[0]  # first column name
top_item_value = rated_items_sorted.iloc[0, 0]  # first column value (rating)
print("\nTop recommended item:", top_item_name, "with predicted rating:", top_item_value)