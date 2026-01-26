import pandas as pd


#Load ratings
u_data_cols = ['user_id', 'item_id', 'rating', 'timestamp']
u_data = pd.read_csv(r'data/ml-100k/u.data', sep='\t', names=u_data_cols)
u_data.head()  #inspect first rows


#Load movie info
u_item_cols = [
    'movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL',
    'unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy',
    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
    'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]
u_item = pd.read_csv(r'data/ml-100k/u.item', sep='|', names=u_item_cols, encoding='latin-1')
u_item.head()


#Load user info
u_user_cols = ['user_id', 'age', 'gender', 'occupation', 'zip_code']
u_user = pd.read_csv(r'data/ml-100k/u.user', sep='|', names=u_user_cols)
u_user.head()


#Merge datasets
merged = pd.merge(u_data, u_item, left_on='item_id', right_on='movie_id', how='left')
merged = pd.merge(merged, u_user, on='user_id', how='left')
merged.drop(columns=['movie_id'], inplace=True)

merged.head()  #check merged table


#Save to CSV
merged.to_csv('data/ml-100k.csv', index=False)

merged.shape



#Drop unnecessary columns
#'video_release_date' is mostly empty, 'IMDb_URL' is optional
merged_clean = merged.drop(columns=['video_release_date', 'IMDb_URL'])

#Check for missing values
merged_clean.isnull().sum()
#If any, drop or fill
merged_clean = merged_clean.dropna()  #simple approach

#Standardize column types
merged_clean['user_id'] = merged_clean['user_id'].astype(int)
merged_clean['item_id'] = merged_clean['item_id'].astype(int)
merged_clean['rating'] = merged_clean['rating'].astype(int)
merged_clean['age'] = merged_clean['age'].astype(int)

#Combine genres into a single column
genre_cols = [
    'unknown', 'Action', 'Adventure', 'Animation', "Children's", 'Comedy',
    'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror',
    'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
]

#Join genre names where value == 1
merged_clean['genres'] = merged_clean[genre_cols].apply(
    lambda x: ','.join([genre for genre in genre_cols if x[genre]==1]), axis=1
)

#Drop original genre columns
merged_clean = merged_clean.drop(columns=genre_cols)


merged_clean.to_csv('data/ml-100k.csv', index=False)
merged_clean.shape


#Load csv
ratings = pd.read_csv('data/ml-latest-small/ratings.csv')
movies = pd.read_csv('data/ml-latest-small/movies.csv')
tags = pd.read_csv('data/ml-latest-small/tags.csv')
links = pd.read_csv('data/ml-latest-small/links.csv')

#merge csvs
merged = pd.merge(ratings, movies, on='movieId', how='left')
merged = pd.merge(merged, links, on='movieId', how='left')


#Aggregate tags per movie per user into a single column
tags_agg = tags.groupby(['userId', 'movieId'])['tag'].apply(lambda x: '|'.join(x)).reset_index()
merged = pd.merge(merged, tags_agg, on=['userId', 'movieId'], how='left')
merged.rename(columns={'tag':'tags'}, inplace=True)



#Convert timestamp to readable date
merged['timestamp'] = pd.to_datetime(merged['timestamp'], unit='s')

#Fill missing tags with empty string
merged['tags'] = merged['tags'].fillna('')

#split genres into a list
merged['genres'] = merged['genres'].apply(lambda x: x.split('|') if pd.notnull(x) else [])


#Save cleaned dataset
merged.to_csv('data/ml-latest-small.csv', index=False)



# ml_100k = pd.read_csv('data/ml-100k.csv')  #from previous step

# #Load second dataset (ml-latest-small)
# ml_small = pd.read_csv('data/ml-latest-small.csv')

# #Find titles present in both datasets
# common_titles = set(ml_100k['title']).intersection(set(ml_small['title']))

# print(f'Number of titles in both datasets: {len(common_titles)}')
# print(common_titles)