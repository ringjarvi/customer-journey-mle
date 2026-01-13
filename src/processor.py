import pandas as pd
import glob
import os

class ClickstreamProcessor:
    def __init__(self, data_dir="../data/"):
        self.data_dir = data_dir

    def load_events(self):
        """Loads the main behavioral sequence data (events.csv)."""
        path = os.path.join(self.data_dir, 'events.csv')
        return pd.read_csv(path)

    def merge_item_properties(self):
        """
        Merges multi-part item property files and optimizes memory.
        Retail Rocket properties come in 2 parts and are very large.
        """
        files = glob.glob(os.path.join(self.data_dir, "item_properties_part*.csv"))
        
        # Use 'category' and 'int32' to save RAM on your Mac
        storage_types = {'property': 'category', 'itemid': 'int32'}
        
        props = pd.concat(
            (pd.read_csv(f, dtype=storage_types) for f in files), 
            ignore_index=True
        )
        
        # Keep only the latest version of a property for each item
        return props.sort_values('timestamp').drop_duplicates(['itemid', 'property'], keep='last')

    def create_sequences(self, df):
        """Groups events by visitorid chronologically."""
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.sort_values(['visitorid', 'timestamp'])
        # Creates a list of actions per user
        return df.groupby('visitorid')['event'].apply(list).reset_index()