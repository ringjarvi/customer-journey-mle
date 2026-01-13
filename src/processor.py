import pandas as pd
import glob
import os

class ClickstreamProcessor:
    def __init__(self, data_dir="../data/"):
        self.data_dir = data_dir

    def load_events(self):
        """
        Loads behavioral sequences. 
        Retail Rocket events have a 5th column specifically for transactions.
        """
        path = os.path.join(self.data_dir, 'events.csv')
        
        # We define names to ensure the 5th column (transactionid) is captured
        # without throwing a 'ParserError' due to unequal column lengths.
        col_names = ['timestamp', 'visitorid', 'event', 'itemid', 'transactionid']
        
        df = pd.read_csv(path, names=col_names, header=0)
        
        # Convert Unix ms to Datetime immediately
        df['timestamp_dt'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        return df

    def merge_item_properties(self):
        """
        Combines multi-part snapshots and filters for the most recent state.
        """
        files = glob.glob(os.path.join(self.data_dir, "item_properties_part*.csv"))
        
        # Optimize memory using category types
        storage_types = {'property': 'category', 'itemid': 'int32'}
        
        props = pd.concat(
            (pd.read_csv(f, dtype=storage_types) for f in files), 
            ignore_index=True
        )
        
        # Retail Rocket logic: Keep only the latest snapshot for each property/item
        props = props.sort_values('timestamp').drop_duplicates(['itemid', 'property'], keep='last')
        return props

    def get_user_sequences(self, df):
        """Groups actions chronologically per visitor."""
        df = df.sort_values(['visitorid', 'timestamp'])
        return df.groupby('visitorid')['event'].apply(list).reset_index()

    def get_item_metadata(self, props_df, item_id):
        """Retrieves all properties for a specific item."""
        return props_df[props_df['itemid'] == item_id]

    def get_top_properties(self, props_df, n=10):
        """Identifies the most frequent properties (e.g., categoryid)."""
        return props_df['property'].value_counts().head(n)

    def create_intent_features(self, events_df, props_df):
        """
        Engineers features for Task 1: 
        Maps user view history to category affinity.
        """
        # Join events with categoryid
        cat_only = props_df[props_df['property'] == 'categoryid']
        enriched = events_df.merge(cat_only[['itemid', 'value']], on='itemid', how='left')
        
        # Calculate 'Category Momentum' (views per category)
        affinity = enriched[enriched['event'] == 'view'].groupby(['visitorid', 'value']).size()
        return affinity.reset_index(name='view_count')