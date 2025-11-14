import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import os

# 类别描述
descriptions = {
    "Melanoma": "In an image, describe the distinctive visual features of melanoma, including irregular borders and asymmetry.",
    "Melanocytic nevus": "In an image, describe the distinctive visual features of melanocytic nevus, typically round or oval with a smooth border.",
    "Basal cell carcinoma": "In an image, describe the distinctive visual features of basal cell carcinoma, such as pearly, translucent nodules.",
    "Actinic keratosis": "In an image, describe the distinctive visual features of actinic keratosis, including rough, scaly patches on sun-damaged skin.",
    "Benign keratosis": "In an image, describe the distinctive visual features of benign keratosis, usually raised with a wart-like texture.",
    "Dermatofibroma": "In an image, describe the distinctive visual features of dermatofibroma, characterized by a firm, raised nodule with a brownish color.",
    "Vascular lesion": "In an image, describe the distinctive visual features of vascular lesion, showing red or purple coloration from dilated blood vessels."
}

# 初始化 GPT-2 模型和 Tokenizer
model_name = "gpt2"  # 可以替换成更强的模型，例如 GPT-3，LLaMA 等
model = GPT2LMHeadModel.from_pretrained(model_name, output_hidden_states=True)
tokenizer = GPT2Tokenizer.from_pretrained(model_name)


# 生成并保存每个类别的hy
def generate_and_save_hy(description, category_name):
    # 将文本描述转换为模型输入
    inputs = tokenizer(description, return_tensors="pt")

    # 获取模型的输出，包含每层的hidden states
    with torch.no_grad():
        outputs = model(**inputs)

    # 获取所有层的 hidden states
    hidden_states = outputs.hidden_states  # 这里会返回每一层的hidden state（包含多个层）

    # 获取每层最后一个token的hidden state并拼接
    all_layers_hy = [hidden_states[i][:,-1, :] for i in range(len(hidden_states))]  # 每层最后一个token的hidden state
    hy = torch.stack(all_layers_hy, dim=1).squeeze(0)  # 拼接所有层的hidden states
    print(hy.shape)
    # 保存到文件
    os.makedirs("llm_representations/isic", exist_ok=True)
    file_path = f"llm_representations/isic/{category_name}.pth"
    torch.save(hy, file_path)
    print(f"Saved {category_name} hy to {file_path}")


# 为每个类别生成并保存 hy
for category, description in descriptions.items():
    generate_and_save_hy(description, category)
