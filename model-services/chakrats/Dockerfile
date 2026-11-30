FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

# torch MUST come from the CUDA 12.6 index: the default PyPI wheel is built against
# CUDA 13, which proteus' driver 535 cannot init, so the model would silently run on
# CPU (models-24). requirements.txt's torch==2.13.0 is satisfied by 2.13.0+cu126.
# TORCH_INDEX=https://download.pytorch.org/whl/cpu builds a CPU image for local tests.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
RUN pip install --no-cache-dir --upgrade "pip>=25"
RUN pip install --no-cache-dir --index-url ${TORCH_INDEX} \
        torch==2.13.0

RUN pip install --no-cache-dir -r requirements.txt

# The license check runs once, before the first download; never wait on a browser.
ENV YHATMODELS_NO_BROWSER=1
# torch >= 2.13 routes some CUDA ops to Triton, which needs a C compiler this image lacks.
ENV TORCH_DISABLE_NATIVE_JIT=1

COPY app/ ./app/

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
