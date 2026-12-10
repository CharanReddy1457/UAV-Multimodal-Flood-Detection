# ============================================================
# app.py
# UAV FLOOD ANALYSIS SYSTEM
#
# VQA + YOLO + U-NET + GRAD-CAM++ + INTERNVL3-8B
# ============================================================

import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
import tensorflow as tf
import torch

from PIL import Image

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import (
    EfficientNetV2S,
    MobileNetV2
)

from transformers import (
    BertTokenizer,
    BertModel,
    AutoProcessor,
    AutoModelForImageTextToText,
    BitsAndBytesConfig
)

from ultralytics import YOLO
from peft import PeftModel


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = (
    "/raid/home/ansuman/"
    "CS23B1058_work/project"
)

FLOOD_DIR = os.path.join(
    PROJECT_ROOT,
    "Flood_Detection"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "Models"
)


# ------------------------------------------------------------
# YOLO
# ------------------------------------------------------------

YOLO_MODEL_PATH = os.path.join(
    FLOOD_DIR,
    "runs",
    "detect",
    "flood_yolo2",
    "weights",
    "best.pt"
)


# ------------------------------------------------------------
# VQA
# ------------------------------------------------------------

VQA_WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "Attention.h5"
)

TOKENIZER_PATH = os.path.join(
    MODEL_DIR,
    "tokenizer_A.pkl"
)

LABEL_ENCODER_PATH = os.path.join(
    MODEL_DIR,
    "label_encoder_A.pkl"
)


# ------------------------------------------------------------
# U-NET
# ------------------------------------------------------------

SEG_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "water_segmentation.h5"
)


# ------------------------------------------------------------
# INTERNVL3
# ------------------------------------------------------------

VLM_MODEL_ID = (
    "OpenGVLab/InternVL3-8B-hf"
)

VLM_OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "vlm_flood_adapter_internvl3_8b"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

IMG_SIZE = (224, 224)

MAX_LEN = 32

NUM_OBJ_FEATURES = 3

YOLO_CONF_THRESHOLD = 0.40

WATER_THRESHOLD = 0.50


# ============================================================
# 3. VERIFY REQUIRED FILES
# ============================================================

REQUIRED_FILES = {

    "YOLO model":
        YOLO_MODEL_PATH,

    "VQA weights":
        VQA_WEIGHTS_PATH,

    "Tokenizer":
        TOKENIZER_PATH,

    "Label encoder":
        LABEL_ENCODER_PATH,

    "U-Net model":
        SEG_MODEL_PATH,

    "InternVL3 adapter":
        VLM_OUTPUT_DIR
}


missing_files = []

for name, path in REQUIRED_FILES.items():

    if not os.path.exists(path):

        missing_files.append(
            f"{name}: {path}"
        )


if missing_files:

    st.error(
        "The following required files/folders were not found:"
    )

    for item in missing_files:

        st.code(item)

    st.stop()


# ============================================================
# 4. STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="UAV Flood Analysis",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 5. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 34px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 16px;
        color: #666666;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 23px;
        font-weight: 650;
        margin-top: 25px;
        margin-bottom: 12px;
    }

    .answer-box {
        padding: 16px 20px;
        border-radius: 10px;
        background-color: #f5f7fa;
        border-left: 5px solid #2f80ed;
        margin-top: 8px;
        margin-bottom: 15px;
    }

    .system-box {
        padding: 12px;
        border-radius: 10px;
        background-color: #f5f7fa;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🌊 UAV Flood Analysis System'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Evidence-grounded flood assessment using
    VQA, U-Net, YOLOv8, Grad-CAM++ and InternVL3-8B
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ System")

    st.success(
        "All models configured"
    )

    st.markdown(
        """
        ### Components

        • Flood VQA  
        • YOLOv8 Detection  
        • MobileNetV2 U-Net  
        • Grad-CAM++  
        • Water-Attention Analysis  
        • InternVL3-8B QLoRA  

        ---
        
        ### Detection Classes

        🏠 House  
        🛣️ Road  
        🚗 Vehicle  

        ---

        ### Supported Questions

        • Flood severity  
        • Object counting  
        • Object presence  
        • Flood relationships  
        • Evidence-grounded explanations
        """
    )


# ============================================================
# 8. LOAD VQA + YOLO + U-NET
# ============================================================

@st.cache_resource(
    show_spinner="Loading VQA, YOLO and U-Net models..."
)
def load_perception_models():

    # --------------------------------------------------------
    # TOKENIZER
    # --------------------------------------------------------

    import pickle

    with open(
        TOKENIZER_PATH,
        "rb"
    ) as f:

        tokenizer = pickle.load(f)


    # --------------------------------------------------------
    # LABEL ENCODER
    # --------------------------------------------------------

    with open(
        LABEL_ENCODER_PATH,
        "rb"
    ) as f:

        label_encoder = pickle.load(f)


    # --------------------------------------------------------
    # BERT
    # --------------------------------------------------------

    bert_model = BertModel.from_pretrained(
        "bert-base-uncased"
    )

    bert_model.eval()

    for param in bert_model.parameters():

        param.requires_grad = False


    # --------------------------------------------------------
    # YOLO
    # --------------------------------------------------------

    yolo_model = YOLO(
        YOLO_MODEL_PATH
    )


    # --------------------------------------------------------
    # BERT LAYER
    # --------------------------------------------------------

    class BertLayer(
        tf.keras.layers.Layer
    ):

        def __init__(
            self,
            bert_model,
            **kwargs
        ):

            super().__init__(
                **kwargs
            )

            self.bert = bert_model

            self.bert.eval()


        def call(
            self,
            inputs
        ):

            input_ids, attention_mask = inputs


            def pytorch_forward(
                ids_np,
                mask_np
            ):

                ids_np = np.atleast_2d(
                    ids_np
                )

                mask_np = np.atleast_2d(
                    mask_np
                )


                ids_t = torch.tensor(
                    ids_np,
                    dtype=torch.long
                )

                mask_t = torch.tensor(
                    mask_np,
                    dtype=torch.long
                )


                with torch.no_grad():

                    outputs = self.bert(
                        input_ids=ids_t,
                        attention_mask=mask_t
                    )


                pooled = (
                    outputs.pooler_output
                )


                return (
                    pooled
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )


            output = tf.py_function(
                func=pytorch_forward,
                inp=[
                    input_ids,
                    attention_mask
                ],
                Tout=tf.float32
            )


            output.set_shape(
                (
                    None,
                    self.bert.config.hidden_size
                )
            )


            return output


    # --------------------------------------------------------
    # VQA MODEL
    # --------------------------------------------------------

    image_input = layers.Input(
        shape=(224, 224, 3),
        name="image_input"
    )

    input_ids = layers.Input(
        shape=(MAX_LEN,),
        dtype=tf.int32,
        name="input_ids"
    )

    attention_mask = layers.Input(
        shape=(MAX_LEN,),
        dtype=tf.int32,
        name="attention_mask"
    )

    object_input = layers.Input(
        shape=(NUM_OBJ_FEATURES,),
        dtype=tf.float32,
        name="object_input"
    )


    # --------------------------------------------------------
    # IMAGE BRANCH
    # --------------------------------------------------------

    img_base = EfficientNetV2S(
        weights="imagenet",
        include_top=False,
        input_tensor=image_input
    )

    img_base.trainable = False

    conv_features = (
        img_base.output
    )


    img_feat = (
        layers.GlobalAveragePooling2D(
            name="img_gap"
        )(
            conv_features
        )
    )


    img_feat = layers.Dense(
        256,
        activation="relu",
        name="img_dense"
    )(img_feat)


    img_feat = (
        layers.LayerNormalization()
        (img_feat)
    )


    # --------------------------------------------------------
    # TEXT BRANCH
    # --------------------------------------------------------

    bert_layer = BertLayer(
        bert_model,
        name="bert_encoder"
    )

    bert_layer.trainable = False


    text_feat = bert_layer(
        [
            input_ids,
            attention_mask
        ]
    )


    text_feat = layers.Dense(
        256,
        activation="relu",
        name="text_dense"
    )(text_feat)


    text_feat = (
        layers.LayerNormalization()
        (text_feat)
    )


    # --------------------------------------------------------
    # OBJECT BRANCH
    # --------------------------------------------------------

    obj_feat = (
        layers.LayerNormalization(
            name="object_norm"
        )(
            object_input
        )
    )


    obj_feat = layers.Dense(
        128,
        activation="relu",
        name="object_dense"
    )(obj_feat)


    obj_feat = layers.Dense(
        256,
        activation="relu",
        name="object_projection"
    )(obj_feat)


    # --------------------------------------------------------
    # TOKENS
    # --------------------------------------------------------

    img_token = layers.Reshape(
        (1, 256)
    )(img_feat)


    text_token = layers.Reshape(
        (1, 256)
    )(text_feat)


    obj_token = layers.Reshape(
        (1, 256)
    )(obj_feat)


    vision_tokens = layers.Concatenate(
        axis=1,
        name="vision_tokens"
    )(
        [
            img_token,
            obj_token
        ]
    )


    # --------------------------------------------------------
    # MULTI-HEAD CROSS ATTENTION
    # --------------------------------------------------------

    cross_attention = (
        layers.MultiHeadAttention(
            num_heads=4,
            key_dim=64,
            dropout=0.1,
            name="cross_attention"
        )
    )


    attention_output = (
        cross_attention(
            query=text_token,
            key=vision_tokens,
            value=vision_tokens
        )
    )


    # --------------------------------------------------------
    # TRANSFORMER BLOCK
    # --------------------------------------------------------

    x = layers.Add()(
        [
            text_token,
            attention_output
        ]
    )


    x = layers.LayerNormalization()(
        x
    )


    ff = layers.Dense(
        256,
        activation="relu"
    )(x)


    ff = layers.Dropout(
        0.1
    )(ff)


    ff = layers.Dense(
        256
    )(ff)


    x = layers.Add()(
        [
            x,
            ff
        ]
    )


    x = layers.LayerNormalization()(
        x
    )


    # --------------------------------------------------------
    # CLASSIFIER
    # --------------------------------------------------------

    x = layers.Flatten()(x)


    x = layers.Dense(
        256,
        activation="relu"
    )(x)


    x = layers.Dropout(
        0.4
    )(x)


    x = layers.Dense(
        128,
        activation="relu"
    )(x)


    x = layers.Dropout(
        0.2
    )(x)


    num_classes = len(
        label_encoder.classes_
    )


    vqa_output = layers.Dense(
        num_classes,
        activation="softmax",
        name="vqa_output"
    )(x)


    vqa_model = Model(
        inputs={
            "image_input": image_input,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "object_input": object_input
        },
        outputs=vqa_output,
        name="Flood_Multimodal_VQA"
    )


    vqa_model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=5e-5
        ),
        loss="sparse_categorical_crossentropy",
        metrics=[
            "accuracy"
        ]
    )


    # --------------------------------------------------------
    # LOAD VQA WEIGHTS
    # --------------------------------------------------------

    vqa_model.load_weights(
        VQA_WEIGHTS_PATH
    )


    # --------------------------------------------------------
    # U-NET CUSTOM FUNCTIONS
    # --------------------------------------------------------

    def dice_loss(
        y_true,
        y_pred
    ):

        smooth = 1e-6

        intersection = tf.reduce_sum(
            y_true * y_pred,
            axis=[1, 2, 3]
        )

        denominator = tf.reduce_sum(
            y_true + y_pred,
            axis=[1, 2, 3]
        )

        dice = (
            2.0 * intersection + smooth
        ) / (
            denominator + smooth
        )

        return (
            1.0 -
            tf.reduce_mean(dice)
        )


    def combined_seg_loss(
        y_true,
        y_pred
    ):

        bce = tf.keras.losses.binary_crossentropy(
            y_true,
            y_pred
        )

        bce = tf.reduce_mean(
            bce
        )

        return (
            bce +
            dice_loss(
                y_true,
                y_pred
            )
        )


    def dice_metric(
        y_true,
        y_pred
    ):

        y_pred = tf.cast(
            y_pred > WATER_THRESHOLD,
            tf.float32
        )

        intersection = tf.reduce_sum(
            y_true * y_pred,
            axis=[1, 2, 3]
        )

        denominator = tf.reduce_sum(
            y_true + y_pred,
            axis=[1, 2, 3]
        )

        dice = (
            2.0 * intersection + 1e-6
        ) / (
            denominator + 1e-6
        )

        return tf.reduce_mean(
            dice
        )


    def iou_metric(
        y_true,
        y_pred
    ):

        y_pred = tf.cast(
            y_pred > WATER_THRESHOLD,
            tf.float32
        )

        intersection = tf.reduce_sum(
            y_true * y_pred,
            axis=[1, 2, 3]
        )

        union = tf.reduce_sum(
            y_true +
            y_pred -
            y_true * y_pred,
            axis=[1, 2, 3]
        )

        return tf.reduce_mean(
            (
                intersection + 1e-6
            ) /
            (
                union + 1e-6
            )
        )


    # --------------------------------------------------------
    # LOAD U-NET
    # --------------------------------------------------------

    seg_model = tf.keras.models.load_model(
        SEG_MODEL_PATH,
        custom_objects={
            "combined_seg_loss":
                combined_seg_loss,

            "dice_metric":
                dice_metric,

            "iou_metric":
                iou_metric
        }
    )


    # --------------------------------------------------------
    # GRAD-CAM MODEL
    # --------------------------------------------------------

    grad_model = Model(
        inputs=vqa_model.inputs,
        outputs=[
            img_base.output,
            vqa_model.output
        ]
    )


    return {
        "tokenizer":
            tokenizer,

        "label_encoder":
            label_encoder,

        "bert_model":
            bert_model,

        "yolo_model":
            yolo_model,

        "vqa_model":
            vqa_model,

        "seg_model":
            seg_model,

        "grad_model":
            grad_model
    }


# ============================================================
# 9. LOAD PERCEPTION MODELS
# ============================================================

perception = (
    load_perception_models()
)


tokenizer = perception[
    "tokenizer"
]

label_encoder = perception[
    "label_encoder"
]

yolo_model = perception[
    "yolo_model"
]

vqa_model = perception[
    "vqa_model"
]

seg_model = perception[
    "seg_model"
]

grad_model = perception[
    "grad_model"
]


# ============================================================
# 10. YOLO FUNCTIONS
# ============================================================

CLASS_NAME_MAP = {

    0: "House",

    1: "Road",

    2: "Vehicle"
}


@st.cache_data(
    show_spinner=False
)
def cached_yolo_detection(
    image_path
):

    results = yolo_model.predict(
        image_path,
        conf=YOLO_CONF_THRESHOLD,
        verbose=False
    )

    return results


def run_yolo(
    image_path
):

    return yolo_model.predict(
        image_path,
        conf=YOLO_CONF_THRESHOLD,
        verbose=False
    )


def extract_object_features(
    image_path
):

    results = run_yolo(
        image_path
    )

    confidence_sums = np.zeros(
        NUM_OBJ_FEATURES,
        dtype=np.float32
    )


    for result in results:

        if result.boxes is None:

            continue


        for box in result.boxes:

            cls_id = int(
                box.cls
            )

            confidence = float(
                box.conf
            )


            if (
                cls_id <
                NUM_OBJ_FEATURES
            ):

                confidence_sums[
                    cls_id
                ] += confidence


    return confidence_sums


yolo_feature_cache = {}


def get_cached_object_features(
    image_path
):

    if image_path not in yolo_feature_cache:

        yolo_feature_cache[
            image_path
        ] = extract_object_features(
            image_path
        )


    return yolo_feature_cache[
        image_path
    ]


def count_objects(
    image_path,
    target_class=None
):

    results = run_yolo(
        image_path
    )


    counts = {

        "House": 0,

        "Road": 0,

        "Vehicle": 0
    }


    for result in results:

        if result.boxes is None:

            continue


        for box in result.boxes:

            cls_id = int(
                box.cls
            )


            if cls_id not in CLASS_NAME_MAP:

                continue


            class_name = (
                CLASS_NAME_MAP[
                    cls_id
                ]
            )


            if target_class is None:

                counts[
                    class_name
                ] += 1

            elif (
                class_name.lower()
                ==
                target_class.lower()
            ):

                counts[
                    class_name
                ] += 1


    if target_class is None:

        return counts


    return counts.get(
        target_class,
        0
    )


# ============================================================
# 11. QUESTION CLASSIFICATION
# ============================================================

def classify_question(
    question
):

    q = (
        question
        .lower()
        .strip()
    )


    relation_patterns = [

        "surrounded by water",

        "covered by water",

        "under water",

        "underwater",

        "submerged",

        "flooded",

        "in water",

        "affected by water",

        "near the water"
    ]


    if any(
        pattern in q
        for pattern in relation_patterns
    ):

        return "relation"


    count_patterns = [

        "how many",

        "number of",

        "count of",

        "how much"
    ]


    if any(
        pattern in q
        for pattern in count_patterns
    ):

        return "count"


    presence_patterns = [

        "are there",

        "is there",

        "any vehicles",

        "any houses",

        "any roads",

        "vehicles present",

        "houses present",

        "roads present",

        "visible"
    ]


    if any(
        pattern in q
        for pattern in presence_patterns
    ):

        return "presence"


    severity_patterns = [

        "flood severity",

        "severity level",

        "severity of flood",

        "flood level",

        "how severe",

        "severity"
    ]


    if any(
        pattern in q
        for pattern in severity_patterns
    ):

        return "severity"


    return "relation"


# ============================================================
# 12. YOLO QUESTION ANSWER
# ============================================================

def get_target_class(
    question
):

    q = question.lower()


    if any(
        word in q
        for word in [
            "house",
            "houses",
            "building",
            "buildings"
        ]
    ):

        return "House"


    if any(
        word in q
        for word in [
            "road",
            "roads",
            "street"
        ]
    ):

        return "Road"


    if any(
        word in q
        for word in [
            "vehicle",
            "vehicles",
            "car",
            "cars"
        ]
    ):

        return "Vehicle"


    return None


def answer_yolo_question(
    image_path,
    question
):

    target_class = (
        get_target_class(
            question
        )
    )


    if target_class is None:

        return (
            "I could not identify "
            "a supported object class."
        )


    count = count_objects(
        image_path,
        target_class
    )


    qtype = classify_question(
        question
    )


    if qtype == "count":

        return str(count)


    if qtype == "presence":

        return (
            "Yes"
            if count > 0
            else "No"
        )


    return "No answer"


# ============================================================
# 13. VQA PREDICTION
# ============================================================

def predict_vqa(
    image_path,
    question
):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE
    )


    image = tf.keras.utils.img_to_array(
        image
    )


    image = (
        tf.keras.applications
        .efficientnet_v2
        .preprocess_input(
            np.expand_dims(
                image,
                axis=0
            )
        )
    )


    object_vector = (
        np.expand_dims(
            get_cached_object_features(
                image_path
            ),
            axis=0
        )
    )


    encoded = tokenizer(
        [question],
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="np"
    )


    probabilities = (
        vqa_model.predict(
            {
                "image_input":
                    image,

                "input_ids":
                    tf.convert_to_tensor(
                        encoded[
                            "input_ids"
                        ]
                    ),

                "attention_mask":
                    tf.convert_to_tensor(
                        encoded[
                            "attention_mask"
                        ]
                    ),

                "object_input":
                    object_vector
            },
            verbose=0
        )[0]
    )


    class_id = int(
        np.argmax(
            probabilities
        )
    )


    confidence = float(
        probabilities[
            class_id
        ]
    )


    answer = (
        label_encoder
        .inverse_transform(
            [class_id]
        )[0]
    )


    return {

        "answer":
            answer,

        "confidence":
            confidence,

        "probabilities":
            probabilities
    }


# ============================================================
# 14. GRAD-CAM++
# ============================================================

def gradcam_plus_plus(
    img_array,
    question,
    object_vector
):

    encoded = tokenizer(
        [question],
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="np"
    )


    input_ids = (
        tf.convert_to_tensor(
            encoded[
                "input_ids"
            ]
        )
    )


    attention_mask = (
        tf.convert_to_tensor(
            encoded[
                "attention_mask"
            ]
        )
    )


    with tf.GradientTape() as tape:

        conv_outputs, predictions = (
            grad_model(
                {
                    "image_input":
                        img_array,

                    "input_ids":
                        input_ids,

                    "attention_mask":
                        attention_mask,

                    "object_input":
                        object_vector
                },
                training=False
            )
        )


        class_idx = tf.argmax(
            predictions[0],
            output_type=tf.int32
        )


        score = predictions[
            0,
            class_idx
        ]


        tape.watch(
            conv_outputs
        )


        gradients = tape.gradient(
            score,
            conv_outputs
        )


    conv_outputs = conv_outputs[0]

    gradients = gradients[0]


    gradients_squared = tf.square(
        gradients
    )


    gradients_cubed = (
        gradients_squared *
        gradients
    )


    activation_sum = (
        tf.reduce_sum(
            conv_outputs,
            axis=(0, 1),
            keepdims=True
        )
    )


    alpha_denominator = (
        2.0 * gradients_squared
        +
        gradients_cubed *
        activation_sum
    )


    alpha_denominator = tf.where(
        tf.abs(
            alpha_denominator
        ) > 1e-8,

        alpha_denominator,

        tf.ones_like(
            alpha_denominator
        )
    )


    alpha = (
        gradients_squared /
        alpha_denominator
    )


    positive_gradients = (
        tf.nn.relu(
            gradients
        )
    )


    weights = (
        tf.reduce_sum(
            alpha *
            positive_gradients,
            axis=(0, 1)
        )
    )


    heatmap = (
        tf.reduce_sum(
            conv_outputs *
            weights,
            axis=-1
        )
    )


    heatmap = tf.nn.relu(
        heatmap
    )


    heatmap = heatmap.numpy()


    max_value = np.max(
        heatmap
    )


    if max_value > 0:

        heatmap = (
            heatmap /
            max_value
        )


    return (
        heatmap.astype(
            np.float32
        ),

        int(
            class_idx
        )
    )


# ============================================================
# 15. PERCEPTION EVIDENCE
# ============================================================

def get_perception_evidence(
    image_path,
    question="What is the flood severity?"
):

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    pil_image = (
        tf.keras.utils.load_img(
            image_path,
            target_size=IMG_SIZE
        )
    )


    image_array = (
        tf.keras.utils.img_to_array(
            pil_image
        )
    )


    vqa_input = (
        tf.keras.applications
        .efficientnet_v2
        .preprocess_input(
            np.expand_dims(
                image_array,
                axis=0
            )
        )
    )


    # --------------------------------------------------------
    # YOLO
    # --------------------------------------------------------

    object_vector = (
        np.expand_dims(
            get_cached_object_features(
                image_path
            ),
            axis=0
        )
    )


    object_counts = (
        count_objects(
            image_path
        )
    )


    # --------------------------------------------------------
    # VQA
    # --------------------------------------------------------

    vqa_result = predict_vqa(
        image_path,
        question
    )


    # --------------------------------------------------------
    # GRAD-CAM++
    # --------------------------------------------------------

    heatmap, pred_idx = (
        gradcam_plus_plus(
            vqa_input,
            question,
            object_vector
        )
    )


    heatmap = cv2.resize(
        heatmap,
        (
            IMG_SIZE[1],
            IMG_SIZE[0]
        )
    )


    # --------------------------------------------------------
    # WATER SEGMENTATION
    # --------------------------------------------------------

    seg_input = (
        image_array.astype(
            np.float32
        ) / 255.0
    )


    seg_input = np.expand_dims(
        seg_input,
        axis=0
    )


    water_probability = (
        seg_model.predict(
            seg_input,
            verbose=0
        )[0, :, :, 0]
    )


    water_mask = (
        water_probability >
        WATER_THRESHOLD
    ).astype(
        np.float32
    )


    # --------------------------------------------------------
    # WATER COVERAGE
    # --------------------------------------------------------

    water_coverage = (
        np.mean(
            water_mask
        ) * 100.0
    )


    # --------------------------------------------------------
    # WATER ATTENTION
    # --------------------------------------------------------

    total_attention = (
        np.sum(
            heatmap
        )
    )


    if total_attention > 0:

        water_attention = (
            np.sum(
                heatmap *
                water_mask
            )
            /
            total_attention
        ) * 100.0

    else:

        water_attention = 0.0


    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {

        "image_path":
            image_path,

        "question":
            question,

        "vqa_prediction":
            vqa_result[
                "answer"
            ],

        "vqa_confidence":
            vqa_result[
                "confidence"
            ],

        "water_coverage_percent":
            float(
                water_coverage
            ),

        "water_attention_percent":
            float(
                water_attention
            ),

        "houses_detected":
            int(
                object_counts[
                    "House"
                ]
            ),

        "roads_detected":
            int(
                object_counts[
                    "Road"
                ]
            ),

        "vehicles_detected":
            int(
                object_counts[
                    "Vehicle"
                ]
            ),

        "object_feature_vector":
            object_vector[
                0
            ].tolist(),

        "water_mask":
            water_mask,

        "heatmap":
            heatmap,

        "predicted_class_id":
            int(
                pred_idx
            )
    }


# ============================================================
# 16. INTERNVL3
# ============================================================

@st.cache_resource(
    show_spinner="Loading InternVL3-8B..."
)
def load_internvl3():

    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )
    )


    base_vlm = (
        AutoModelForImageTextToText
        .from_pretrained(
            VLM_MODEL_ID,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
    )


    vlm_processor = (
        AutoProcessor
        .from_pretrained(
            VLM_MODEL_ID,
            trust_remote_code=True
        )
    )


    vlm_model = (
        PeftModel.from_pretrained(
            base_vlm,
            VLM_OUTPUT_DIR
        )
    )


    vlm_model.eval()


    device = next(
        vlm_model.parameters()
    ).device


    return (
        vlm_model,
        vlm_processor,
        device
    )


# ============================================================
# 17. LOAD INTERNVL3
# ============================================================

with st.spinner(
    "Preparing InternVL3-8B..."
):

    (
        vlm_model,
        vlm_processor,
        vlm_device
    ) = load_internvl3()


# ============================================================
# 18. INTERNVL3 EXPLANATION
# ============================================================

def generate_vlm_explanation(
    image_path,
    question
):

    evidence = (
        get_perception_evidence(
            image_path,
            "What is the flood severity?"
        )
    )


    prompt = f"""
You are an evidence-grounded UAV flood assessment assistant.

Analyze the aerial image together with the supplied perception
evidence and answer the user's question.

Use ONLY information supported by:
1. The UAV image.
2. The supplied perception evidence.

Perception evidence:

- Flood classifier prediction:
  {evidence['vqa_prediction']}

- Flood classifier confidence:
  {evidence['vqa_confidence'] * 100:.2f}%

- Water coverage:
  {evidence['water_coverage_percent']:.2f}%

- Grad-CAM++ attention overlapping predicted water:
  {evidence['water_attention_percent']:.2f}%

- Houses detected by YOLO:
  {evidence['houses_detected']}

- Roads detected by YOLO:
  {evidence['roads_detected']}

- Vehicles detected by YOLO:
  {evidence['vehicles_detected']}

User question:
{question}

Instructions:

1. Give the direct answer first.
2. Explain the answer using the supplied measurements.
3. Use the aerial image as visual context.
4. Do not invent objects that are not supported.
5. Do not claim Grad-CAM++ proves causality.
6. Do not invent water depth.
7. Do not invent casualty information.
8. Do not invent infrastructure damage.
9. Do not invent weather information.
10. If the evidence is insufficient, explicitly say so.
11. Keep the response professional and concise.
""".strip()


    messages = [

        {
            "role": "user",

            "content": [

                {
                    "type": "image"
                },

                {
                    "type": "text",
                    "text": prompt
                }
            ]
        }
    ]


    image = (
        Image.open(
            image_path
        ).convert("RGB")
    )


    text_prompt = (
        vlm_processor
        .apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    )


    inputs = (
        vlm_processor(
            text=[
                text_prompt
            ],
            images=[
                image
            ],
            padding=True,
            return_tensors="pt"
        )
    )


    inputs = {

        k: (
            v.to(vlm_device)
            if torch.is_tensor(v)
            else v
        )

        for k, v in inputs.items()
    }


    vlm_model.eval()


    with torch.no_grad():

        generated_ids = (
            vlm_model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                num_beams=1
            )
        )


    generated_ids_trimmed = [

        output_ids[
            input_ids.shape[-1]:
        ]

        for input_ids,
        output_ids
        in zip(
            inputs["input_ids"],
            generated_ids
        )
    ]


    response = (
        vlm_processor
        .batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True
        )[0]
        .strip()
    )


    return {

        "response":
            response,

        "evidence":
            evidence
    }


# ============================================================
# 19. FINAL FLOOD ANALYSIS ROUTER
# ============================================================

def analyze_flood_image(
    image_path,
    question
):

    qtype = classify_question(
        question
    )


    # --------------------------------------------------------
    # COUNT
    # --------------------------------------------------------

    if qtype == "count":

        answer = (
            answer_yolo_question(
                image_path,
                question
            )
        )


        object_counts = (
            count_objects(
                image_path
            )
        )


        return {

            "route":
                "YOLO",

            "question_type":
                qtype,

            "answer":
                answer,

            "evidence": {

                "object_counts":
                    object_counts
            }
        }


    # --------------------------------------------------------
    # PRESENCE
    # --------------------------------------------------------

    if qtype == "presence":

        answer = (
            answer_yolo_question(
                image_path,
                question
            )
        )


        object_counts = (
            count_objects(
                image_path
            )
        )


        return {

            "route":
                "YOLO",

            "question_type":
                qtype,

            "answer":
                answer,

            "evidence": {

                "object_counts":
                    object_counts
            }
        }


    # --------------------------------------------------------
    # SIMPLE SEVERITY
    # --------------------------------------------------------

    if (
        qtype == "severity"

        and not any(
            word in question.lower()

            for word in [
                "why",
                "explain",
                "reason",
                "evaluate",
                "justify"
            ]
        )
    ):

        result = (
            predict_vqa(
                image_path,
                question
            )
        )


        return {

            "route":
                "VQA",

            "question_type":
                qtype,

            "answer":
                result[
                    "answer"
                ],

            "confidence":
                result[
                    "confidence"
                ]
        }


    # --------------------------------------------------------
    # COMPLEX / RELATION
    # --------------------------------------------------------

    vlm_result = (
        generate_vlm_explanation(
            image_path,
            question
        )
    )


    return {

        "route":
            "VQA + U-Net + YOLO + "
            "Grad-CAM++ + InternVL3",

        "question_type":
            qtype,

        "answer":
            vlm_result[
                "response"
            ],

        "evidence":
            vlm_result[
                "evidence"
            ]
    }


# ============================================================
# 20. PROFESSIONAL YOLO VISUALIZATION
# ============================================================

def create_yolo_visualization(
    image_path
):

    image = cv2.imread(
        image_path
    )


    if image is None:

        return None


    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    output = image.copy()


    results = yolo_model.predict(
        source=image_path,
        conf=0.30,
        verbose=False
    )


    # --------------------------------------------------------
    # Professional colors
    #
    # House   = Blue
    # Road    = Orange
    # Vehicle = Green
    # --------------------------------------------------------

    color_map = {

        "House":
            (30, 144, 255),

        "Road":
            (255, 165, 0),

        "Vehicle":
            (50, 205, 50)
    }


    for result in results:

        if result.boxes is None:

            continue


        for box in result.boxes:

            confidence = float(
                box.conf
            )


            if confidence < 0.30:

                continue


            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            class_id = int(
                box.cls
            )


            label_name = (
                CLASS_NAME_MAP.get(
                    class_id,
                    "Object"
                )
            )


            color = (
                color_map.get(
                    label_name,
                    (255, 255, 255)
                )
            )


            # ------------------------------------------------
            # Bounding box
            # ------------------------------------------------

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2
            )


            # ------------------------------------------------
            # Label
            # ------------------------------------------------

            label = (
                f"{label_name} "
                f"{confidence:.2f}"
            )


            font = (
                cv2.FONT_HERSHEY_SIMPLEX
            )


            font_scale = 0.45

            thickness = 1


            (
                text_width,
                text_height
            ), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )
            )


            label_y1 = max(
                0,
                y1 - text_height - 8
            )


            cv2.rectangle(
                output,
                (
                    x1,
                    label_y1
                ),
                (
                    x1 +
                    text_width +
                    8,
                    y1
                ),
                color,
                -1
            )


            cv2.putText(
                output,
                label,
                (
                    x1 + 4,
                    y1 - 5
                ),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )


    return output


# ============================================================
# 21. IMAGE UPLOAD
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📷 Upload UAV Image'
    '</div>',
    unsafe_allow_html=True
)


uploaded_file = st.file_uploader(
    "Choose a flood image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ]
)


# ============================================================
# 22. MAIN APPLICATION
# ============================================================

if uploaded_file is not None:

    # --------------------------------------------------------
    # TEMPORARY IMAGE
    # --------------------------------------------------------

    suffix = os.path.splitext(
        uploaded_file.name
    )[1]


    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix
    ) as tmp:

        tmp.write(
            uploaded_file.getbuffer()
        )

        image_path = tmp.name


    # --------------------------------------------------------
    # ORIGINAL IMAGE
    # --------------------------------------------------------

    original_image = np.array(
        Image.open(
            image_path
        ).convert("RGB")
    )


    # ========================================================
    # IMAGE INFORMATION
    # ========================================================

    c1, c2, c3 = st.columns(3)


    with c1:

        st.metric(
            "Width",
            f"{original_image.shape[1]} px"
        )


    with c2:

        st.metric(
            "Height",
            f"{original_image.shape[0]} px"
        )


    with c3:

        st.metric(
            "Image",
            uploaded_file.name
        )


    # ========================================================
    # GENERATE PERCEPTION
    # ========================================================

    with st.spinner(
        "Analyzing image with VQA, YOLO and U-Net..."
    ):

        perception_evidence = (
            get_perception_evidence(
                image_path,
                "What is the flood severity?"
            )
        )


    # ========================================================
    # WATER MASK
    # ========================================================

    water_mask = np.asarray(
        perception_evidence.get(
            "water_mask",
            np.zeros(
                original_image.shape[:2]
            )
        )
    )


    if (
        water_mask.shape[:2]
        != original_image.shape[:2]
    ):

        water_mask = cv2.resize(
            water_mask.astype(
                np.uint8
            ),
            (
                original_image.shape[1],
                original_image.shape[0]
            ),
            interpolation=cv2.INTER_NEAREST
        )


    # ========================================================
    # HEATMAP
    # ========================================================

    heatmap = np.asarray(
        perception_evidence.get(
            "heatmap",
            np.zeros(
                original_image.shape[:2],
                dtype=np.float32
            )
        )
    )


    if heatmap.size > 0:

        if heatmap.max() > 0:

            heatmap = (
                heatmap -
                heatmap.min()
            ) / (
                heatmap.max()
                -
                heatmap.min()
                +
                1e-8
            )


    if (
        heatmap.shape[:2]
        != original_image.shape[:2]
    ):

        heatmap = cv2.resize(
            heatmap.astype(
                np.float32
            ),
            (
                original_image.shape[1],
                original_image.shape[0]
            ),
            interpolation=cv2.INTER_LINEAR
        )


    # ========================================================
    # YOLO VISUALIZATION
    # ========================================================

    yolo_image = (
        create_yolo_visualization(
            image_path
        )
    )


    # ========================================================
    # VISUAL EVIDENCE
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '🔍 Visual Evidence'
        '</div>',
        unsafe_allow_html=True
    )


    water_percent = (
        perception_evidence[
            "water_coverage_percent"
        ]
    )


    attention_percent = (
        perception_evidence[
            "water_attention_percent"
        ]
    )


    # --------------------------------------------------------
    # FIVE IMAGES — ONLY ONCE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(15, 3.0)
    )


    # 1 — Original

    axes[0].imshow(
        original_image
    )

    axes[0].set_title(
        "Original",
        fontsize=10,
        fontweight="bold"
    )

    axes[0].axis("off")


    # 2 — Water

    axes[1].imshow(
        water_mask,
        cmap="Blues"
    )

    axes[1].set_title(
        f"Water Segmentation\n"
        f"{water_percent:.2f}%",
        fontsize=10,
        fontweight="bold"
    )

    axes[1].axis("off")


    # 3 — Grad-CAM++

    axes[2].imshow(
        heatmap,
        cmap="jet"
    )

    axes[2].set_title(
        "Grad-CAM++",
        fontsize=10,
        fontweight="bold"
    )

    axes[2].axis("off")


    # 4 — Attention

    axes[3].imshow(
        original_image
    )

    axes[3].imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )

    axes[3].set_title(
        f"Attention Overlay\n"
        f"{attention_percent:.2f}%",
        fontsize=10,
        fontweight="bold"
    )

    axes[3].axis("off")


    # 5 — YOLO

    axes[4].imshow(
        yolo_image
    )

    axes[4].set_title(
        "YOLO Detection",
        fontsize=10,
        fontweight="bold"
    )

    axes[4].axis("off")


    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.82,
        bottom=0.02,
        wspace=0.03
    )


    fig.suptitle(
        "Flood Perception & Visual Evidence",
        fontsize=13,
        fontweight="bold"
    )


    st.pyplot(
        fig,
        use_container_width=True
    )


    plt.close(fig)


    # ========================================================
    # PERCEPTION SUMMARY
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '📊 Perception Summary'
        '</div>',
        unsafe_allow_html=True
    )


    c1, c2, c3, c4 = st.columns(4)


    with c1:

        st.metric(
            "Flood Prediction",
            perception_evidence[
                "vqa_prediction"
            ]
        )


    with c2:

        st.metric(
            "Confidence",
            f"{perception_evidence['vqa_confidence'] * 100:.2f}%"
        )


    with c3:

        st.metric(
            "Water Coverage",
            f"{water_percent:.2f}%"
        )


    with c4:

        st.metric(
            "Water Attention",
            f"{attention_percent:.2f}%"
        )


    c1, c2, c3 = st.columns(3)


    with c1:

        st.metric(
            "🏠 Houses",
            perception_evidence[
                "houses_detected"
            ]
        )


    with c2:

        st.metric(
            "🛣️ Roads",
            perception_evidence[
                "roads_detected"
            ]
        )


    with c3:

        st.metric(
            "🚗 Vehicles",
            perception_evidence[
                "vehicles_detected"
            ]
        )


    # ========================================================
    # QUESTION SECTION
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '💬 Ask About the Image'
        '</div>',
        unsafe_allow_html=True
    )


    question = st.text_input(
        "Enter your question",
        placeholder=(
            "Example: Are houses surrounded by water?"
        )
    )


    st.markdown(
        "**Quick questions:**"
    )


    quick_questions = [

        "What is the flood severity?",

        "How many houses are there?",

        "How many vehicles are there?",

        "Are there any vehicles present?",

        "Are roads visible?",

        "Are houses surrounded by water?",

        "Explain why this scene is considered a high or low flood."
    ]


    quick_cols = st.columns(3)


    selected_question = None


    for i, q in enumerate(
        quick_questions
    ):

        with quick_cols[
            i % 3
        ]:

            if st.button(
                q,
                key=f"quick_question_{i}",
                use_container_width=True
            ):

                selected_question = q


    if selected_question is not None:

        question = selected_question


    # ========================================================
    # ANALYZE QUESTION
    # ========================================================

    if st.button(
        "🔎 Analyze Question",
        type="primary",
        use_container_width=True
    ):

        if not question.strip():

            st.warning(
                "Please enter a question."
            )

        else:

            with st.spinner(
                "Generating answer..."
            ):

                try:

                    result = (
                        analyze_flood_image(
                            image_path,
                            question
                        )
                    )


                    # ------------------------------------------------
                    # RESULT
                    # ------------------------------------------------

                    st.markdown(
                        '<div class="section-title">'
                        '💡 Analysis Result'
                        '</div>',
                        unsafe_allow_html=True
                    )


                    answer = result.get(
                        "answer",
                        "No answer"
                    )


                    st.markdown(
                        f"""
                        <div class="answer-box">
                        <b>Answer</b><br><br>
                        {answer}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                    # ------------------------------------------------
                    # ROUTE
                    # ------------------------------------------------

                    r1, r2 = st.columns(2)


                    with r1:

                        st.info(
                            "Route: "
                            +
                            str(
                                result.get(
                                    "route",
                                    "Unknown"
                                )
                            )
                        )


                    with r2:

                        st.info(
                            "Question Type: "
                            +
                            str(
                                result.get(
                                    "question_type",
                                    "Unknown"
                                )
                            )
                        )


                    # ------------------------------------------------
                    # CONFIDENCE
                    # ------------------------------------------------

                    if (
                        "confidence"
                        in result
                    ):

                        st.metric(
                            "Model Confidence",
                            f"{result['confidence'] * 100:.2f}%"
                        )


                    # ------------------------------------------------
                    # EVIDENCE
                    # ------------------------------------------------

                    evidence = (
                        result.get(
                            "evidence"
                        )
                    )


                    if evidence is not None:

                        with st.expander(
                            "📋 Evidence Used",
                            expanded=True
                        ):

                            # YOLO evidence

                            if (
                                "object_counts"
                                in evidence
                            ):

                                counts = (
                                    evidence[
                                        "object_counts"
                                    ]
                                )


                                e1, e2, e3 = (
                                    st.columns(3)
                                )


                                with e1:

                                    st.metric(
                                        "🏠 Houses",
                                        counts.get(
                                            "House",
                                            0
                                        )
                                    )


                                with e2:

                                    st.metric(
                                        "🛣️ Roads",
                                        counts.get(
                                            "Road",
                                            0
                                        )
                                    )


                                with e3:

                                    st.metric(
                                        "🚗 Vehicles",
                                        counts.get(
                                            "Vehicle",
                                            0
                                        )
                                    )


                            # Full perception evidence

                            elif (
                                "vqa_prediction"
                                in evidence
                            ):

                                e1, e2 = (
                                    st.columns(2)
                                )


                                with e1:

                                    st.write(
                                        "**Flood Prediction:**",
                                        evidence[
                                            "vqa_prediction"
                                        ]
                                    )

                                    st.write(
                                        "**Flood Confidence:**",
                                        f"{evidence['vqa_confidence'] * 100:.2f}%"
                                    )

                                    st.write(
                                        "**Water Coverage:**",
                                        f"{evidence['water_coverage_percent']:.2f}%"
                                    )


                                with e2:

                                    st.write(
                                        "**Water Attention:**",
                                        f"{evidence['water_attention_percent']:.2f}%"
                                    )

                                    st.write(
                                        "**Houses:**",
                                        evidence[
                                            "houses_detected"
                                        ]
                                    )

                                    st.write(
                                        "**Roads:**",
                                        evidence[
                                            "roads_detected"
                                        ]
                                    )

                                    st.write(
                                        "**Vehicles:**",
                                        evidence[
                                            "vehicles_detected"
                                        ]
                                    )


                except Exception as e:

                    st.error(
                        "Analysis failed: "
                        f"{type(e).__name__}: {e}"
                    )


else:

    # ========================================================
    # EMPTY STATE
    # ========================================================

    st.info(
        "Upload a UAV flood image to begin analysis."
    )


    st.markdown(
        """
        ### System Capabilities

        **🌊 Flood Severity**  
        Classifies the flood scene as High or Low.

        **💧 Water Segmentation**  
        Estimates the percentage of the image covered by
        predicted water.

        **🎯 Grad-CAM++**  
        Shows the regions receiving model attention.

        **🏠 YOLOv8**  
        Detects houses, roads and vehicles.

        **🤖 InternVL3-8B**  
        Generates evidence-grounded explanations for
        complex flood-related questions.
        """
    )