import pandas as pd
import re

# Load test data
df = pd.read_excel('test.csv')

# Drop unnecessary column
df = df.drop('Unnamed: 0', axis=1)
df.columns = ['message', 'sentiment']

# Function to predict intent based on message content
def predict_intent(message):
    message_lower = message.lower()
    
    # Complaint keywords
    complaint_keywords = ['problem', 'issue', 'broken', 'error', 'fail', 'crash', 'bug', 
                         'slow', 'lag', 'freeze', 'not working', 'terrible', 'awful', 'bad', 
                         'poor', 'worse', 'disappointed', 'unhappy']
    
    # Sales/interest keywords
    sales_keywords = ['buy', 'purchase', 'price', 'cost', 'sale', 'offer', 'deal', 'interested',
                     'tell me more', 'more about', 'what\'s', 'information', 'product', 'package']
    
    # Request/help keywords
    request_keywords = ['help', 'how do', 'how to', 'reset', 'update', 'change', 'need', 
                       'can you', 'could you', 'please', 'assist', 'support']
    
    # Check for complaint
    if any(keyword in message_lower for keyword in complaint_keywords):
        return 'complaint'
    
    # Check for sales
    elif any(keyword in message_lower for keyword in sales_keywords):
        return 'sales'
    
    # Check for request
    elif any(keyword in message_lower for keyword in request_keywords):
        return 'request'
    
    # Default to other
    else:
        return 'other'

# Apply intent prediction
df['intent'] = df['message'].apply(predict_intent)

# Reorder columns
df = df[['message', 'sentiment', 'intent']]

# Save to CSV
df.to_csv('data_with_intent.csv', index=False)

print("✓ Created data_with_intent.csv")
print(f"Total records: {len(df)}")
print("\nIntent distribution:")
print(df['intent'].value_counts())
print("\nSentiment distribution:")
print(df['sentiment'].value_counts())
print("\nSample rows:")
print(df.head(10))
