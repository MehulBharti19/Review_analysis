
"""
Train a simple Fake Review Detector (TF-IDF + LogisticRegression)
Saves:
 - prototype/fake_review_model.joblib
 - prototype/tfidf_vectorizer.joblib
"""
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

real_reviews = [
    
    "The saree is beautiful and the fabric quality is excellent. Loved the color and stitching.",
    "Fast delivery, item as described. Good packaging and responsive seller.",
    "Great product. The blouse material is soft and comfortable. Size fits perfectly.",
    "Happy with the purchase. Colors were accurate and the finish was superb.",
    "Very satisfied. The product lasted longer than expected and customer support was helpful.",
    "Authentic product, genuine leather, good craftsmanship. Highly recommended.",
    "Received on time. Packaging was intact. Item exactly as shown in photos.",
    "Quality is top notch. Stitching and fabric both are premium.",
    "The product arrived with no defects. Size guide worked well for me.",
    "Excellent seller, provided updates during shipping and resolved my query quickly.",
    "Decent for the price. The material of the kurti is a bit thin, but the print is lovely. Good for casual wear.",
    "Delivery was delayed by 3 days, but the product itself is worth it. The bedsheet color is exactly like the picture.",
    "I had to return the first one because of a size issue, but the exchange process was smooth. The new one fits well.",
    "The watch looks good, but the battery drains faster than advertised. Lasts about a day with normal use.",
    "One of the buttons on the shirt was loose, had to fix it myself. Otherwise, the fabric and fit are good.",
    "These bluetooth earphones connected easily. Sound quality is average, but perfectly fine for calls and podcasts.",
    "The non-stick pan works as expected. It's lightweight and heats evenly. Let's see how the coating holds up over time.",
    "Product quality is okay, not great. You get what you pay for. The color is slightly different from what was shown on the app.",
    "Used it for a party and got many compliments. The embroidery is neat, though a few threads were coming out.",
    "Packaging could have been better, the box was crushed on one side. Luckily the item inside was not damaged.",
    "The seller was helpful, they sent me a video of the product on request before I placed the order.",
    "I've been using this mixer grinder for a month now. It's noisy but powerful. Does the job well.",
    "The color started to fade a little after the second wash. The design is nice, but I'm a bit disappointed with the fabric quality.",
    "It's a simple and elegant piece of jewelry. Smaller than it appears in the photos, but I actually prefer it this way.",
    "The instructions manual was missing, had to search for a tutorial online to assemble it. The product itself is sturdy."
]

fake_reviews = [
    
    "Buy this now! Best ever, contact seller for discount. Five stars guaranteed!",
    "Amazing product! Trusted seller. Visit our shop for more items. Cheap price!",
    "Best quality, 100% genuine, get it now. Limited stock, hurry!",
    "Fake positive review. I got it for free and was asked to post a good review.",
    "This seller is great. Check other listings. Discount code inside. Highly recommend!",
    "Excellent!!! Awesome!!! Love it!!! Buy from this store. Very cheap.",
    "Promotional review, seller compensated me. Highly recommend others to buy.",
    "Superb product, super fast shipping. Contact on WhatsApp for more.",
    "Five star product! Seller provided free gift. Must buy from this seller.",
    "Guaranteed quality, DM to place bulk orders, exclusive deals for buyers.",
    "WOW! JUST WOW! 🤩 Best purchase of 2025! Everyone should buy this product right now! 💯💯",
    "This is a must buy. I repeat, a must buy. Excellent must buy product. Fast delivery. Must buy.",
    "Good quality product. My friend also bought this. We are both very happy. Seller is number 1.",
    "Follow my user profile for more honest reviews on great products like this one. #style #deal",
    "Product arrived in just 1 day! Flawless. Perfect. The seller is the most trusted on this entire platform.",
    "All my customers in Guwahati loved this. The margin is very high for resellers. Will order 50 more pieces.",
    "The best you can get at this price. This is an awesome item. Totally awesome. Just go for it.",
    "Get this and you will not regret it. 10/10. A+++++ seller. Very cooperative.",
    "This review is part of a paid partnership with the seller. The product is of good quality.",
    "🎉🎉🎉 Absolutely fantastic! My entire family is buying this now. Don't wait, order today!",
    "Please check my catalog for similar items. I am also a seller. This product is good for the price.",
    "I cannot describe in words how good this is. It's simply the best. Best. Best. Best.",
    "Seller is a very nice person, gave me extra discount because I am a new buyer. Thank you.",
    "If you want the best, you have found it. Stop searching and click the buy button. You're welcome.",
    "My review is simple: 5 stars. That's all you need to know. Go and get it."
]

X = real_reviews + fake_reviews
y = [0]*len(real_reviews) + [1]*len(fake_reviews)  # 0 = genuine, 1 = fake

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, shuffle=True)

# vectorize
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# model
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_tfidf, y_train)

# evaluate
y_pred = clf.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["genuine","fake"])

print("Accuracy:", acc)
print(report)

# save
os.makedirs("prototype", exist_ok=True)
joblib.dump(clf, "prototype/fake_review_model.joblib")
joblib.dump(vectorizer, "prototype/tfidf_vectorizer.joblib")
print("Model and vectorizer saved to prototype/")

# sample prediction
sample = ["The blouse material is soft and fits well. Delivered on time, great packaging."]
x = vectorizer.transform(sample)
p = clf.predict_proba(x)[0][1]
print("Sample fake prob:", p)
