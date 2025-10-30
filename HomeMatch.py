import os
import openai
from langchain_openai import OpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import numpy as np
from typing import List, Dict
import json

# Configuration
os.environ["OPENAI_API_KEY"] = "voc-1046055724126677451577769009ae6ce5f62.78094050"
os.environ["OPENAI_API_BASE"] = "https://openai.vocareum.com/v1"

class HomeMatch:
    def __init__(self):
        """Initialize the HomeMatch application with LLM and embeddings."""
        self.llm = OpenAI(temperature=0.7, max_tokens=500)
        self.embeddings = OpenAIEmbeddings()
        self.vector_db = None
        self.listings = []
        
    def generate_listings(self, num_listings: int = 10) -> List[Dict]:
        """
        Generate diverse and realistic real estate listings using LLM.
        
        Args:
            num_listings: Number of listings to generate (default: 10)
            
        Returns:
            List of dictionaries containing real estate listings
        """
        print(f"Generating {num_listings} real estate listings...")
        
        # Prompt template for generating diverse listings
        prompt_template = """Generate a realistic real estate listing with the following details:
        
        Property Type: {property_type}
        Location Style: {location_style}

        Create a detailed listing including:
        1. Address (make up a realistic street address)
        2. Price
        3. Number of bedrooms and bathrooms
        4. Square footage
        5. Key features and amenities
        6. Description of the neighborhood
        7. Special characteristics

        Format the response as a structured description."""

        # Define diverse property combinations
        property_types = ["Single Family Home", "Condo", "Townhouse", "Luxury Villa", "Ranch House"]
        locations = ["Urban Downtown", "Suburban Family Area", "Beachfront", "Mountain View", "Historic District", "Golf Course Community"]
        
        listings = []
        
        for i in range(num_listings):
            prop_type = property_types[i % len(property_types)]
            location = locations[i % len(locations)]
            
            prompt = prompt_template.format(
                property_type=prop_type,
                location_style=location
            )
            
            # Generate listing using LLM
            listing_text = self.llm.invoke(prompt)
            
            listing = {
                "id": f"listing_{i+1}",
                "property_type": prop_type,
                "location_style": location,
                "description": listing_text.strip()
            }
            
            listings.append(listing)
            print(f"Generated listing {i+1}/{num_listings}")
        
        self.listings = listings
        return listings
    
    def create_vector_database(self):
        """
        Create a vector database and store listing embeddings.
        Uses Chroma as the vector store.
        """
        print("\nCreating vector database...")
        
        if not self.listings:
            raise ValueError("No listings available. Generate listings first.")
        
        # Extract texts and metadata from listings
        texts = []
        metadatas = []
        
        for listing in self.listings:
            # Combine all listing information for embedding
            full_text = f"{listing['property_type']} - {listing['location_style']}\n{listing['description']}"
            texts.append(full_text)
            metadatas.append({
                "id": listing["id"],
                "property_type": listing["property_type"],
                "location_style": listing["location_style"]
            })
        
        # Create vector store with embeddings
        self.vector_db = Chroma.from_texts(
            texts=texts,
            embedding=self.embeddings,
            metadatas=metadatas,
            collection_name="real_estate_listings"
        )
        
        print(f"Vector database created with {len(texts)} listings")
        return self.vector_db
    
    def semantic_search(self, buyer_preferences: str, top_k: int = 3) -> List[Dict]:
        """
        Perform semantic search to find listings matching buyer preferences.
        
        Args:
            buyer_preferences: Text description of what the buyer is looking for
            top_k: Number of top matching listings to return
            
        Returns:
            List of matching listings with similarity scores
        """
        print(f"\nSearching for listings matching: '{buyer_preferences}'")
        
        if self.vector_db is None:
            raise ValueError("Vector database not initialized. Create database first.")
        
        # Perform similarity search
        results = self.vector_db.similarity_search_with_score(
            buyer_preferences,
            k=top_k
        )
        
        matched_listings = []
        for doc, score in results:
            # Find the original listing
            listing_id = doc.metadata["id"]
            original_listing = next(
                (l for l in self.listings if l["id"] == listing_id),
                None
            )
            
            if original_listing:
                matched_listings.append({
                    "listing": original_listing,
                    "similarity_score": float(score),
                    "matched_text": doc.page_content
                })
        
        print(f"Found {len(matched_listings)} matching listings")
        return matched_listings
    
    def generate_personalized_description(
        self, 
        listing: Dict, 
        buyer_preferences: str
    ) -> str:
        """
        Generate a personalized description for a listing based on buyer preferences.
        The personalization highlights relevant features without changing facts.
        
        Args:
            listing: The real estate listing dictionary
            buyer_preferences: Buyer's preferences and requirements
            
        Returns:
            Personalized description string
        """
        prompt = f"""You are a real estate agent creating a personalized property description.

        Original Listing:
        {listing['description']}

        Buyer Preferences:
        {buyer_preferences}

        Task: Create a personalized description that:
        1. Keeps ALL factual information from the original listing (price, size, bedrooms, bathrooms, address, etc.)
        2. Emphasizes features that match the buyer's preferences
        3. Uses engaging language that appeals to this specific buyer
        4. Maintains honesty - do not add features that aren't in the original listing
        5. Structure the description to highlight what matters most to this buyer

        Personalized Description:"""

        personalized_desc = self.llm.invoke(prompt)
        return personalized_desc.strip()
    
    def find_and_personalize(
        self, 
        buyer_preferences: str, 
        top_k: int = 3
    ) -> List[Dict]:
        """
        Complete workflow: search for listings and generate personalized descriptions.
        
        Args:
            buyer_preferences: Buyer's preferences and requirements
            top_k: Number of listings to return
            
        Returns:
            List of listings with personalized descriptions
        """
        # Step 1: Semantic search
        matched_listings = self.semantic_search(buyer_preferences, top_k)
        
        # Step 2: Generate personalized descriptions
        print("\nGenerating personalized descriptions...")
        results = []
        
        for i, match in enumerate(matched_listings):
            listing = match["listing"]
            
            personalized_desc = self.generate_personalized_description(
                listing,
                buyer_preferences
            )
            
            results.append({
                "listing_id": listing["id"],
                "property_type": listing["property_type"],
                "location_style": listing["location_style"],
                "original_description": listing["description"],
                "personalized_description": personalized_desc,
                "similarity_score": match["similarity_score"]
            })
            
            print(f"Personalized listing {i+1}/{len(matched_listings)}")
        
        return results
    
    def display_results(self, results: List[Dict]):
        """Display the search results in a readable format."""
        print("\n" + "="*80)
        print("HOMEMATCH RESULTS")
        print("="*80)
        
        for i, result in enumerate(results, 1):
            print(f"\n--- LISTING {i} ---")
            print(f"ID: {result['listing_id']}")
            print(f"Type: {result['property_type']}")
            print(f"Location: {result['location_style']}")
            print(f"Match Score: {result['similarity_score']:.4f}")
            print(f"\nPERSONALIZED DESCRIPTION:")
            print(result['personalized_description'])
            print("\n" + "-"*80)


def main():
    """Main function to demonstrate the HomeMatch application."""
    
    # Initialize HomeMatch
    app = HomeMatch()
    
    # Step 1: Generate synthetic real estate listings
    print("STEP 1: GENERATING SYNTHETIC DATA")
    print("="*80)
    listings = app.generate_listings(num_listings=10)
    
    # Save listings to file for review
    with open('generated_listings.json', 'w') as f:
        json.dump(listings, f, indent=2)
    print("\nListings saved to 'generated_listings.json'")
    
    # Step 2: Create vector database
    print("\n" + "="*80)
    print("STEP 2: CREATING VECTOR DATABASE")
    print("="*80)
    app.create_vector_database()
    
    # Step 3: Example buyer preferences and search
    print("\n" + "="*80)
    print("STEP 3: SEMANTIC SEARCH AND PERSONALIZATION")
    print("="*80)
    
    # Example buyer preferences
    buyer_preferences = """
    I'm looking for a family-friendly home with at least 3 bedrooms and 2 bathrooms.
    I prefer a quiet suburban neighborhood with good schools nearby.
    A backyard for kids to play would be ideal. Modern kitchen is a must.
    Budget is flexible but looking for good value.
    """
    
    print(f"\nBuyer Preferences:\n{buyer_preferences}")
    
    # Find and personalize listings
    results = app.find_and_personalize(buyer_preferences, top_k=3)
    
    # Display results
    app.display_results(results)
    
    print("\n" + "="*80)
    print("You can now try different buyer preferences!")
    print("="*80)
    
    # Example of trying another preference
    print("\n\nTrying another buyer profile...")
    
    buyer_preferences_2 = """
    Looking for a luxury property with ocean or mountain views.
    Want a modern, upscale home with high-end finishes.
    Need space for a home office. Entertaining space is important.
    Premium location preferred.
    """
    
    results_2 = app.find_and_personalize(buyer_preferences_2, top_k=3)
    app.display_results(results_2)


if __name__ == "__main__":
    main()