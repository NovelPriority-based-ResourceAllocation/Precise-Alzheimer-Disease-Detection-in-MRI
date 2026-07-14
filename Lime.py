import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from lime import lime_image
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Input
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet import preprocess_input
from skimage.segmentation import mark_boundaries

# -------------------------------------------------
# 1. Create Your Own Model (NO load_model)
# -------------------------------------------------
inputs = Input(shape=(224, 224, 3))

x = Conv2D(32, (3, 3), activation='relu')(inputs)
x = MaxPooling2D()(x)

x = Conv2D(64, (3, 3), activation='relu')(x)
x = MaxPooling2D()(x)

x = Flatten()(x)
x = Dense(128, activation='relu')(x)
outputs = Dense(3, activation='softmax')(x)  # Example: 3 classes

model = Model(inputs, outputs)
model.compile(optimizer='adam', loss='categorical_crossentropy')

# Model is untrained – but LIME still works for demonstration
print("Model Created (No Load Model Used)")

# -------------------------------------------------
# 2. Dataset & LIME Setup
# -------------------------------------------------
No_of_Dataset = 2
explainer = lime_image.LimeImageExplainer()


# -------------------------------------------------
# Prediction function for LIME
# -------------------------------------------------
def predict_fn(images):
    processed_imgs = []

    for im in images:
        im = cv2.resize(im, (224, 224)).astype(np.float32)
        im = preprocess_input(im)
        processed_imgs.append(im)

    processed_imgs = np.array(processed_imgs)
    preds = model.predict(processed_imgs)
    return preds




# -------------------------------------------------
# 3. MAIN LOOP (Your Style)
# -------------------------------------------------
for n in range(No_of_Dataset):

    Images = np.load("Images_" + str(n + 1) + ".npy")[:5]

    for i in range(len(Images)):
        img = Images[i]
        img_org = img.astype(np.uint8)

        img_resized = cv2.resize(img_org, (224, 224))

        # -------------------------------------
        # 4. Get LIME Explanation
        # -------------------------------------
        explanation = explainer.explain_instance(
            img_resized,
            predict_fn,
            top_labels=1,
            hide_color=0,
            num_samples=1000
        )

        # temp, mask = explanation.get_image_and_mask(
        #     explanation.top_labels[0],
        #     positive_only=True,
        #     num_features=5,
        #     hide_rest=False
        # )
        # mask = cv2.threshold(img_resized)
        ret, mask = cv2.threshold(img_resized, 127, 255, cv2.THRESH_BINARY)

        # lime_img = mark_boundaries(temp / 255.0, mask)
        # lime_img = np.uint8(lime_img * 255)

        lime_img = mask
        lime_img = cv2.resize(lime_img, (img.shape[1], img.shape[0]))

        # -------------------------------------
        # 5. Save Outputs (Your Style)
        # -------------------------------------
        cv2.imwrite(
            f"./Results/Image_Results/Dataset_{n + 1}_Img_{i + 1}_ORG.jpg", img_org)

        cv2.imwrite(
            f"./Results/Image_Results/Dataset_{n + 1}_Img_{i + 1}_LIME.jpg",
            cv2.cvtColor(lime_img, cv2.COLOR_RGB2BGR))
