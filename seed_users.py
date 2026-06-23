import os
import mysql.connector
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash

load_dotenv()

def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 3306)),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


owner_password = generate_password_hash(os.getenv("OWNER_PASSWORD"))
seller_password = generate_password_hash(os.getenv("SELLER_PASSWORD"))

users = [
    {
        "username": "rizqi_bagus",
        "password": owner_password,
        "role": "OWNER",
        "assigned_store": None,
    },
    {
        "username": "admin_overview",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "OVERVIEW",
    },
    {
        "username": "admin_kicksign",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "KICKSIGN",
    },
    {
        "username": "admin_funksion",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "FUNKSION",
    },
    {
        "username": "admin_ozakazik",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "OZAKAZIK",
    },
    {
        "username": "admin_vault",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "VAULT",
    },
    {
        "username": "admin_gugug",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "GUGUG",
    },
    {
        "username": "admin_wild",
        "password": seller_password,
        "role": "ADMIN SELLER",
        "assigned_store": "WILD",
    },
]

conn = get_db_connection()
cursor = conn.cursor()

for user in users:

    cursor.execute(
        "SELECT id FROM users WHERE LOWER(username)=LOWER(%s)",
        (user["username"],)
    )

    if cursor.fetchone():
        print(f"Skip {user['username']}")
        continue

    cursor.execute("""
        INSERT INTO users
        (username,password,role,assigned_store)
        VALUES (%s,%s,%s,%s)
    """, (
        user["username"],
        user["password"],
        user["role"],
        user["assigned_store"]
    ))

    print(f"Inserted {user['username']}")

conn.commit()

cursor.close()
conn.close()

print("Seeder selesai.")