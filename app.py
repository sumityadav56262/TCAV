import os
import torch
import streamlit as st
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from captum.concept import Concept, TCAV

# --- UI CONFIGURATION ---
st.set_page_config(page_title="TCAV Concept Analyzer", layout="wide")
st.title("🦓 Zebra Stripe Analyzer (TCAV)")
st.write("Upload your concept images and target images to see what the AI is thinking.")

# --- HELPER CLASSES ---
class ListDataset(Dataset):
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform
    def __len__(self): return len(self.images)
    def __getitem__(self, idx):
        image = self.images[idx].convert('RGB')
        if self.transform: image = self.transform(image)
        return image

# --- SETUP ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- SIDEBAR: UPLOADS ---
st.sidebar.header("1. Upload Data")
striped_files = st.sidebar.file_uploader("Upload 'Striped' images", accept_multiple_files=True, type=['jpg', 'png', 'jpeg'])
random_files = st.sidebar.file_uploader("Upload 'Random' images", accept_multiple_files=True, type=['jpg', 'png', 'jpeg'])
zebra_files = st.sidebar.file_uploader("Upload 'Zebra' images", accept_multiple_files=True, type=['jpg', 'png', 'jpeg'])

if st.sidebar.button("Run TCAV Analysis"):
    if len(striped_files) > 0 and len(random_files) > 0 and len(zebra_files) > 0:
        with st.spinner("The 'Professor' is analyzing the images..."):
            
            # Convert uploaded files to PIL Images
            striped_imgs = [Image.open(f) for f in striped_files]
            random_imgs = [Image.open(f) for f in random_files]
            zebra_imgs = [Image.open(f) for f in zebra_files]

            # Create Loaders
            striped_loader = DataLoader(ListDataset(striped_imgs, transform), batch_size=min(10, len(striped_imgs)))
            random_loader = DataLoader(ListDataset(random_imgs, transform), batch_size=min(10, len(random_imgs)))
            
            # Prepare Target Inputs
            zebra_inputs = torch.stack([transform(img.convert('RGB')) for img in zebra_imgs])

            # Load Model
            model = models.googlenet(pretrained=True)
            model.eval()

            # Define Concepts
            stripes = Concept(id=0, name="striped", data_iter=striped_loader)
            random = Concept(id=1, name="random", data_iter=random_loader)

            # Run TCAV
            mytcav = TCAV(model=model, layers=['inception4c'])
            # 340 is the ImageNet ID for Zebra
            results = mytcav.interpret(zebra_inputs, [[stripes, random]], target=340)

            # --- DISPLAY RESULTS ---
            st.success("Analysis Complete!")
            
            # Extract scores from the result dictionary
            # result structure is { 'concept_pair': { 'layer': { 'sign_count': [val1, val2] } } }
            score_data = results['0-1']['inception4c']['sign_count']
            stripe_score = float(score_data[0])
            random_score = float(score_data[1])

            col1, col2 = st.columns(2)
            col1.metric("Stripe Importance Score", f"{stripe_score:.2f}")
            col2.metric("Random Importance Score", f"{random_score:.2f}")

            st.subheader("Visual Verdict")
            if stripe_score > 0.5:
                st.write("✅ **Conclusion:** The model relies heavily on **Stripes** to identify Zebras.")
            else:
                st.write("❌ **Conclusion:** Stripes are not a primary factor for this model.")
                
            # Show a simple bar chart
            st.bar_chart({"Stripes": stripe_score, "Random": random_score})
    else:
        st.error("Please upload images for all three categories before running.")

else:
    st.info("Waiting for image uploads. Use the sidebar to upload files.")
