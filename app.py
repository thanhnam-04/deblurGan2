import streamlit as st
from PIL import Image
import numpy as np
import io

# Import hàm xử lý ảnh
from main import deblur_image   # sửa theo file của bạn

st.set_page_config(layout="wide")  # Mở rộng giao diện toàn trang

st.title("AI Image Deblur App")

uploaded_file = st.file_uploader("Tải ảnh bị mờ lên:", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    input_img = Image.open(uploaded_file)

    # 2 cột: ảnh gốc / ảnh xử lý
    col1, col2 = st.columns(2)

    # Ảnh gốc
    with col1:
        st.subheader("Ảnh gốc:")
        st.image(input_img, caption="Input image", use_container_width=True)

    # Xử lý ảnh khi bấm nút
    if st.button("Làm nét ảnh"):
        with st.spinner("Đang xử lý..."):
            # Lưu ảnh tạm
            input_img.save("temp_input.png")

            # Chạy model
            output_path = deblur_image("temp_input.png", "temp_output.png")
            result = Image.open(output_path)

        # Hiển thị ảnh kết quả bên cột 2
        with col2:
            st.subheader("Ảnh sau khi xử lý:")
            st.image(result, caption="Deblurred image", use_container_width=True)

        # Nút tải xuống
        img_bytes = io.BytesIO()
        result.save(img_bytes, format="PNG")

        st.download_button(
            label="Tải ảnh kết quả",
            data=img_bytes.getvalue(),
            file_name="deblurred.png",
            mime="image/png"
        )
