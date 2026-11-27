# 1. Start from an official, lightweight Python image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy ONLY the requirements file first (this leverages Docker caching)
COPY requirements.txt .

# 4. Install the dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of your code (main.py) into the container
COPY main.py .

# 6. Tell Docker which port the app uses (purely documentation)
EXPOSE 8000

# 7. The command to run the app when the container starts
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]