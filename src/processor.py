import pandas as pd
import glob
import os

class ClickstreamProcessor:
    def __init__(self, data_dir="../data/"):
        self.data_dir = data_dir

    def load_events(self):
        """Loads the main behavioral sequence data."""
        path = os.path.join(self.data_dir, 'events.csv')
        return pd.read_csv(path)

    def merge_item_properties(self):
        """
        Merges multi-part item property files and optimizes memory.
        This is essential for the 2-part Retail Rocket properties.
        """
        files = glob.glob(os.path.join(self.data_dir, "item_properties_part*.csv"))
        
        # Use categories to save RAM (MLE best practice)
        props = pd.concat(
            (pd.read_csv(f, dtype={'property': 'category'}) for f in files), 
            ignore_index=True
        )
        
        # Keep only the latest version of a property for each item
        props = props.sort_values('timestamp').drop_duplicates(['itemid', 'property'], keep='last')
        return props

    def create_sequences(self, df):
        """Groups events by visitorid chronologically."""
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.sort_values(['visitorid', 'timestamp'])
        return df.groupby('visitorid')['event'].apply(list).reset_index()