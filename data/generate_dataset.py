import json
import random
import os

# Define categories
categories = ["tech", "sports", "finance", "health"]

# Templates and vocabulary for tech
tech_templates = [
    "The new {device} features a powerful {hardware} processor and improved battery life.",
    "Developers released a new version of the open-source {software} framework today.",
    "Artificial intelligence and neural networks are transforming modern {sub_sector}.",
    "We need to optimize the database query to reduce API response latency.",
    "A major security vulnerability was patched in the latest operating system update.",
    "Cloud computing platforms like AWS and Azure are expanding their server infrastructure.",
    "Cybersecurity experts warn of a new phishing campaign targeting enterprise databases.",
    "The startup raised funding to build a decentralized {software} application.",
    "Silicon Valley tech giants are investing heavily in quantum computing research.",
    "The new software update fixes bugs and improves the user interface design.",
    "Blockchain technology offers decentralized ledger systems for data integrity.",
    "The programming language compiler was updated to support new syntax features."
]
tech_words = {
    "device": ["smartphone", "laptop", "tablet", "smartwatch", "graphics card"],
    "hardware": ["octa-core", "silicon", "GPU", "microchip", "neural engine"],
    "software": ["Python", "JavaScript", "React", "PyTorch", "Kubernetes", "Docker"],
    "sub_sector": ["natural language processing", "computer vision", "generative AI", "robotics"],
    "framework": ["framework", "library", "runtime environment", "engine"]
}

# Templates and vocabulary for sports
sports_templates = [
    "The {team} secured a dramatic victory in the final minutes of the {game}.",
    "The star player signed a record-breaking contract extension worth millions.",
    "The head coach praised the team's defensive strategy in the post-game interview.",
    "The championship tournament was postponed due to inclement weather conditions.",
    "The athlete won a gold medal after setting a new personal record in the race.",
    "Fans gathered at the stadium to cheer for their local team during the playoffs.",
    "The referee made a controversial decision that sparked debate among commentators.",
    "The quarterback threw a stunning touchdown pass in the fourth quarter.",
    "Training camp starts next week to prepare the squad for the upcoming season.",
    "The Olympic runner broke the world record in the 100-meter dash.",
    "The tennis champion advanced to the semi-finals after a grueling three-set match.",
    "The basketball team dominated the court with exceptional passing and rebounds."
]
sports_words = {
    "team": ["Lakers", "Real Madrid", "chiefs", "Yankees", "national team", "underdogs"],
    "game": ["championship game", "derby match", "grand finale", "playoff series", "tournament"]
}

# Templates and vocabulary for finance
finance_templates = [
    "Stock markets experienced a sharp sell-off following the Federal Reserve's statement.",
    "The company's quarterly earnings exceeded analyst expectations, boosting share prices.",
    "Economists warn that rising inflation could force the central bank to raise interest rates.",
    "The government announced tax cuts aimed at stimulating economic growth.",
    "Cryptocurrency values fluctuated wildly after regulatory scrutiny intensified.",
    "Investors are diversifying their portfolios with government bonds and gold assets.",
    "The merger between the two major banking corporations was approved by regulators.",
    "Venture capital firms are funding fintech startups specializing in payment processing.",
    "The fiscal policy changes aim to reduce the national budget deficit.",
    "A rise in unemployment rate signals potential challenges for the domestic economy.",
    "The corporate board declared a quarterly dividend payout for active shareholders.",
    "Global trade tensions are impacting commodity prices and supply chain costs."
]
finance_words = {}

# Templates and vocabulary for health
health_templates = [
    "Medical researchers discovered a promising new treatment for chronic pain.",
    "Doctors recommend a balanced diet and regular exercise to improve cardiovascular health.",
    "The hospital expanded its intensive care unit to handle the influx of patients.",
    "A new study highlights the mental health benefits of daily mindfulness meditation.",
    "Pharmaceutical companies are conducting clinical trials for a preventative vaccine.",
    "Public health officials urge citizens to get their annual flu shots before winter.",
    "The patient showed significant recovery after undergoing minimally invasive surgery.",
    "Nutritionists warn that excessive sugar intake increases the risk of diabetes.",
    "Adequate sleep and hydration are crucial for maintaining a strong immune system.",
    "The clinic offers free blood pressure screenings and wellness consultations.",
    "Genetic research is paving the way for personalized cancer therapies.",
    "Chronic stress can lead to high blood pressure and other medical complications."
]
health_words = {}

def fill_template(template, words):
    res = template
    for key, val_list in words.items():
        placeholder = "{" + key + "}"
        while placeholder in res:
            res = res.replace(placeholder, random.choice(val_list), 1)
    return res

def generate_dataset(num_samples_per_class=350):
    dataset = []
    
    # Tech
    for _ in range(num_samples_per_class):
        template = random.choice(tech_templates)
        sentence = fill_template(template, tech_words)
        dataset.append({"text": sentence, "label": "tech"})
        
    # Sports
    for _ in range(num_samples_per_class):
        template = random.choice(sports_templates)
        sentence = fill_template(template, sports_words)
        dataset.append({"text": sentence, "label": "sports"})
        
    # Finance
    for _ in range(num_samples_per_class):
        template = random.choice(finance_templates)
        sentence = fill_template(template, finance_words)
        dataset.append({"text": sentence, "label": "finance"})
        
    # Health
    for _ in range(num_samples_per_class):
        template = random.choice(health_templates)
        sentence = fill_template(template, health_words)
        dataset.append({"text": sentence, "label": "health"})
        
    random.shuffle(dataset)
    return dataset

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    data = generate_dataset()
    with open("data/dataset.json", "w") as f:
        json.dump(data, f, indent=2)
    print(f"Generated {len(data)} samples and saved to data/dataset.json")
