from flask import Flask, render_template, request, redirect, url_for, session, flash, Response
import io
import mysql.connector
import pandas as pd
import numpy as np
import math
import re
import os
from dotenv import load_dotenv
import joblib
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import datetime as dt
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
load_dotenv()

app.secret_key = os.getenv("SECRET_KEY")

# Koneksi Database MySQL
def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )

# =======================================================================
# FUNGSI CLEANING DATA 
# =======================================================================
def clean_vans_data(df_raw):
    """
    Membersihkan dan menstandarisasi dataset Vans secara menyeluruh (Versi Produksi VSCode).
    Mengadopsi aturan pembersihan terlengkap dari Google Colab untuk sinkronisasi model .pkl.
    """
    temp_df = df_raw.copy()
    
    # Standarisasi nama kolom menjadi huruf kapital 
    temp_df.columns = temp_df.columns.str.strip().str.upper()
    
    # 1. Membersihkan kolom PRICE
    if 'PRICE' in temp_df.columns:
        # Menghapus semua karakter selain angka/titik, lalu ambil bagian numeriknya saja
        temp_df['PRICE'] = temp_df['PRICE'].astype(str).str.replace(r'[^\d.]', '', regex=True)
        temp_df['PRICE'] = pd.to_numeric(temp_df['PRICE'], errors='coerce').fillna(0).astype(int)

    # 2. Membersihkan kolom QTY
    if 'QTY' in temp_df.columns:
        temp_df['QTY'] = pd.to_numeric(temp_df['QTY'], errors='coerce').fillna(0).astype(int)

    # 3. Konversi DATE
    if 'DATE' in temp_df.columns:
        temp_df['DATE'] = pd.to_datetime(temp_df['DATE'], dayfirst=True, errors='coerce')
    
    # 4. PERBAIKAN KOLOM SIZE: Mempertahankan desimal dan menangani format string
    if 'SIZE' in temp_df.columns:
        temp_df['SIZE'] = temp_df['SIZE'].astype(str)
        # Ubah "nan" menjadi "0"
        temp_df.loc[temp_df['SIZE'].str.lower() == 'nan', 'SIZE'] = '0'

        # Menggunakan regex yang mengekstrak angka bulat beserta satu desimal opsional di belakangnya (.5)
        temp_df['SIZE'] = temp_df['SIZE'].str.extract(r'(\d+\.?\d?)')[0].fillna('0')

        # Konversi ke float untuk menormalisasi penulisan angka desimal
        temp_df['SIZE'] = temp_df['SIZE'].astype(float)

        # Kembalikan ke string: hilangkan .0 (misal 40.0 -> 40) tetapi biarkan pecahan aktif (misal 40.5 -> 40.5)
        temp_df['SIZE'] = temp_df['SIZE'].apply(lambda x: str(int(x)) if x.is_integer() else str(x))

    # 5. Standarisasi Kolom PRODUCT_NAME
    if 'PRODUCT_NAME' in temp_df.columns:
        # Bersihkan karakter '?' dan simbol di awal teks
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].astype(str).str.replace(r'^\?+', '', regex=True)
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].astype(str).str.replace(r'\s+VANS$', '', regex=True)
        
        # Ubah ke Uppercase awal agar konsisten
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.upper().str.strip()

        # Menghapus atribut packing & bonus  
        pola_box = r'\+?\s*\b(DOUBLE BOX|DOBLE BOX|DB)\b'
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.replace(pola_box, '', regex=True)

        # Menggabungkan kata sampah 
        junk_pattern = r'\b(PAPERBAG|BUBBLEWARP|2 BUNDLE|RESMI|BUBBLE WARP|BUBBLE WRAP)\b'
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.replace(junk_pattern, '', regex=True)

        # Hapus Kata Sampah (Pola Eksak/Awal-Akhir)
        junk_exact = [
            r'^KAOS KAKI$', r'^KAOS KAKI VANS$', r'^OVERVIEW$',
            r'^SLIP ON SIDE STRIPE BW BW$', r'^SLIP ON CHK$',
            r'^SKATE LOAFER$', r'^AUTHENTIC$', r'^VANS$',
            r'^AUTHENTIC ANAHEIM$', r'^OS VELCRO$',
            r'^SLINGBAG TRANSPARANTT$', r'^SLIP ON CHK B B$', r'^$'
        ]
        junk_exact_pattern = '|'.join(junk_exact)
        temp_df = temp_df[~temp_df['PRODUCT_NAME'].str.contains(junk_exact_pattern, regex=True, na=False)]

        # Standarisasi tipe sepatu, warna, dan aksesoris
        typo_map = {
            # Standarisasi BELT
            r'BELT VANS CHK BLK GRY': 'BELT VANS CHK BLACK GREY',
            r'BELT VANS CHK BLK GREY': 'BELT VANS CHK BLACK GREY',
            r'DEPPSTER BELT CHK BLK GRY': 'BELT VANS CHK BLACK GREY',
            r'BELT VANS CHK BLK GRY VANS': 'BELT VANS CHK BLACK GREY',
            r'BELT VANS BLACK CHECKER': 'BELT VANS CHK BLACK',
            r'BELT VANS BLACK CHK': 'BELT VANS CHK BLACK',
            r'BELT VANS CHK BLK': 'BELT VANS CHK BLACK',

            # Standarisasi OS VELCRO
            r'OS OS VELCRO BW': 'OS VELCRO BW',
            r'\bOS V FULL BLACK\b': 'OS VELCRO FULL BLACK',

            # Standarisasi OS
            r'\bOS PRIMARY CHK BW\b': 'OS PRIMARY BW',
            r'\bOS PRIMARY CHK\b': 'OS PRIMARY BW',
            r'\bOS PRIMARY CHECKERBOARD\b': 'OS PRIMARY BW',
            r'\bOS PRIMARY\b': 'OS PRIMARY BW',
            r'OS PRIMARY BW BW': 'OS PRIMARY BW',
            r'OS CHK PRIMARY BW': 'OS PRIMARY BW',
            r'\bOS SUEDE BBW\b': 'OS BBW',
            r'\bOS AB\b': 'OS FULL BLACK',
            r'\bOS FLAME RED\b': 'OS FLAME BLACK RED',

            # Standarisasi Authentic Pro Skate
            r'AUTHENTIC PRO SKATE': 'AUTHENTIC PRO SKATE BW',
            r'\bAUTHENTIC PRO SKATE BW FULL BLACK\b': 'AUTHENTIC PRO SKATE FULL BLACK',
            r'\bAUTHENTIC PRO SKATE BW BW\b': 'AUTHENTIC PRO SKATE BW',

            # Standarisasi AUTHENTIC ANAHEIM
            r'AUTHENTIC ANAEHIM DX 44 NAVY': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM DX 44 NAVY': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC 44 DX ANAHEIM NAVY': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM DX 44 BW': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAEIM DX \d* BW': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC 44 DX ANAHEIM BW': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM DX \d*': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM DX BW': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM BWBW': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAEIM DX \d*': 'AUTHENTIC ANAHEIM BW',
            r'AUTHENTIC ANAHEIM DX LEOPARD': 'AUTHENTIC ANAHEIM LEOPARD',
            r'AUTHENTIC ANAHEIM 44 DX LEOPARD': 'AUTHENTIC ANAHEIM LEOPARD',

            # Standarisasi KNU
            r'KNU BBW': 'KNU SKOOL BBW',
            r'KNU BW': 'KNU SKOOL BW',
            r'KNU SKOOL RETRO BROWN PINK': 'KNU SKOOL BROWN PINK',
            r'KNU PINK TRUE WHITE': 'KNU SKOOL PINK TRUE WHITE',
            r'KNU NAVY': 'KNU SKOOL NAVY',
            r'KNU SKOOL BLACK WHITE': 'KNU SKOOL BW',
            r'KNU SKOOL RETRO PINK': 'KNU SKOOL BROWN PINK',

            # Standarisasi Vault
            r'OS VAULT OG STRESSED BW': 'VAULT OG OS BW',
            r'OS VAULT OG': 'VAULT OG OS BW',
            r'VAULT OG LX OS BW': 'VAULT OG OS BW',
            r'VAULT OG OS BW BW': 'VAULT OG OS BW',
            r'VAULT OG LX SLIP ON BW': 'VAULT OG SLIP ON BW',
            r'SLIP ON VAULT OG BW': 'VAULT OG SLIP ON BW',
            r'SLIP ON VAULT OG LX BW': 'VAULT OG SLIP ON BW',
            r'SLIP ON VAULT OG CHK BW': 'VAULT OG SLIP ON CHK BW',
            r'VAULT OG LX AUTHENTIC BW': 'VAULT OG AUTHENTIC BW',
            r'AUTHENTIC OG LX STRESSED BW': 'VAULT OG AUTHENTIC BW',
            r'SK8 HIGH OG LX BW': 'VAULT OG SK8 HIGH BW',
            r'AUTHENTIC VAULT OG LX BW': 'VAULT OG AUTHENTIC BW',
            r'AUTHENTIC VAULT OG BW': 'VAULT OG AUTHENTIC BW',
            r'AUTHENTIC VAULT OG STRESSED BW': 'VAULT OG AUTHENTIC BW',

            # Standarisasi STYLE
            r'\bSTYLE V SPORT BDB\b': 'STYLE 36 V SPORT BDB',
            r'STYLE 36 BDB': 'STYLE 36 V SPORT BDB',
            r'STYLE 36 VINTAGE SPORT BDB': 'STYLE 36 V SPORT BDB',
            r'STYLE 36 VINTAGE SPORT BLANC DE BLANC': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE 36 V SPORT BLANC DE BLANC\b': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE 36 V SPORT BDOUBLE BOX\b': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE 36 V SPORT BLANC\b': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE V SPORT BB\b': 'STYLE 36 V SPORT BDB',
            r'STYLE V SPORT BLANC DE BLANC': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE 36 VINTAGE SPORT BLANC DE BLANC\b': 'STYLE 36 V SPORT BDB',
            r'\bSTYLE 36 BLANC DE BLANC\b': 'STYLE 36 V SPORT BDB',
            r'STYLE 36 VINTAGE SPORT BLACK': 'STYLE 36 V SPORT BLACK',
            r'\bSTYLE 36 DECON SF CHK BLUE\b': 'STYLE 36 DECON SF CHK TRUE BLUE',
            r'\bSTYLE 36 DECON SF TRUE BLUE\b': 'STYLE 36 DECON SF CHK TRUE BLUE',
            r'\bSTYLE 8 DECON SF BLACK BLACK\b': 'STYLE 38 DECON SF BLACK BLACK',
            r'STYLE 36 DRESS BLUE MARSHMELLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE 36 DRESS BLUE MARSMALLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE DECON SF CHK TRUE BLUE': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE DECON SF TRUE BLUE MARSHMFULLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE DECON SF TRUE BLUE MARSHMALLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE DRESS BLUE MARSMALLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE 36 DRESSBLUE': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE 36 DRESS BLUE': 'STYLE 36 DRESS BLUE MARSHMALLOW',
            r'STYLE 36 DRESS BLUE MARSHMALLOW MARSHMALLOW': 'STYLE 36 DRESS BLUE MARSHMALLOW',

            # Standarisasi EPOCH
            r'\bEPOCH BLACK BLACK\b': 'EPOCH SPORT BLACK BLACK',
            r'\bEPOCH BW\b': 'EPOCH SPORT BW',
            r'\bEPOCH FULL BLACK\b': 'EPOCH SPORT BLACK BLACK',

            # Standarisasi AUTHENTIC
            r'AITHENTIC': 'AUTHENTIC',
            r'AUTHENTIC PLAID WOVEN' : 'AUTHENTIC PLAID WOVEN WHITE',
            r'AUTHENTIC PLAID WHITE' : 'AUTHENTIC PLAID WOVEN WHITE',
            r'AUTHENTIC PLAID WOVEN WHITE WHITE': 'AUTHENTIC PLAID WOVEN WHITE',
            r'AUTHENTIC PURLE': 'AUTHENTIC PURPLE',
            r'AUTHENTIC RED \.\.\.': 'AUTHENTIC RED',
            r'\bAUTHENTIC AB\b': 'AUTHENTIC FULL BLACK',
            r'AUTHENTIC BW VANS': 'AUTHENTIC BW',
            r'\bAUTHENTIC FULL BLACK ONG\b': 'AUTHENTIC FULL BLACK',
            r'AUTHENTIC CHECKER FIRE BW': 'AUTHENTIC CHK FIRE BW',
            r'AUTHENTIC FIRE CHK': 'AUTHENTIC CHK FIRE BW',

            # Standarisasi PRO SKATE
            r'SK8 LOW BW PRO': 'SK8 LOW PRO SKATE BW',
            r'SLIP ON PRO BW': 'SLIP ON PRO SKATE BW',
            r'SK8 LOW PRO SKATE BW SKATE': 'SK8 LOW PRO SKATE BW',
            r'OS PRO BW': 'OS PRO SKATE BW',

            # Standarisasi SK8
            r'SK8 MID BW': 'SK8 MID REISSUE BW',
            r'SK8 MID REISSUE': 'SK8 MID REISSUE BW',
            r'SK8 REISSUE BW': 'SK8 MID REISSUE BW',
            r'SK8 MID REISSUE BW BW': 'SK8 MID REISSUE BW',
            r'SK8 RECONSTRUCT': 'SK8 LOW RECONSTRUCT BW',
            r'SK8 LOW RECONSTRUCT': 'SK8 LOW RECONSTRUCT BW',
            r'SK8 LOW RECONSTRUCT BW BW': 'SK8 LOW RECONSTRUCT BW',
            r'SK8 LOW RECONSTRUCT BW RECONSTRUCT': 'SK8 LOW RECONSTRUCT BW',
            r'SK8 HI BW': 'SK8 HIGH BW',
            r'\bSK8LOW BW\b': 'SK8 LOW BW',
            r'\bSK8 BW LOW\b': 'SK8 LOW BW',
            r'SK8 LOW CONTRAST \.\.\.': 'SK8 LOW CONTRAST',
            r'SK8 LOW CONTRAST VANS': 'SK8 LOW CONTRAST',
            r'SK8 HIGH BW VANS': 'SK8 HIGH BW',
            r'SK8 LOW BW VANS': 'SK8 LOW BW',
            r'SK8 LOW VANS BW': 'SK8 LOW BW',
            r'SK8 HIGH BW BUBBLE WRAP': 'SK8 HIGH BW',
            r'SK8 LOW CONTRAST BUBBLE WRAP': 'SK8 LOW CONTRAST',

            # Standarisasi SLIP ON
            r'\bSLIP ON CHK B B\b': 'SLIP ON CHK BLACK BLACK',
            r'SLIP ON CHK BB': 'SLIP ON CHK BLACK BLACK',
            r'SLIP ON PEWTER CHK': 'SLIP ON PEWTER',
            r'SLIP ON CHEKERBOARD PEWTER': 'SLIP ON PEWTER',
            r'SLIP ON DAISY CHECKERBOARD BW': 'SLIP ON DAISY',
            r'SLIP ON DAISY PRINT CHECKERBOARD': 'SLIP ON DAISY',
            r'SLIP ON DAISY PRINT CHK BW': 'SLIP ON DAISY',
            r'SLIP ON DAISY PRINT CHK': 'SLIP ON DAISY',
            r'SLIP ON DAISY PRINT': 'SLIP ON DAISY',
            r'SLIP ON DAISY BW': 'SLIP ON DAISY',
            r'CHK DAISY': 'SLIP ON DAISY',
            r'SLIP ON DAISY CHK BW': 'SLIP ON DAISY',
            r'SLIP ON DAISY CHK' : 'SLIP ON DAISY',
            r'CUT N PASTE': 'SLIP ON CAP BW',
            r'SLIP ON PEWTER BLACK': 'SLIP ON PEWTER',
            r'SLIP ON SIDESTRIP BW': 'SLIP ON SIDE STRIPE BW',
            r'SLIP ON SIDESTRIPE BW': 'SLIP ON SIDE STRIPE BW',
            r'SLIP ON SIDE STRIPE BW BW': 'SLIP ON SIDE STRIPE BW',
            r'\bSLIP ON SIDE STRIPE\b': 'SLIP ON SIDE STRIPE BW',
            r'SLIP ON SIDE STRIPE BW NAVY': 'SLIP ON SIDE STRIPE NAVY',
            r'SLIP ON SIDEWFULL': 'SLIP ON SIDE WALL',
            r'SLIP ON SIDEWALL': 'SLIP ON SIDE WALL',
            r'SLIP ON CAP BW BW': 'SLIP ON CAP BW',
            r'CUT PASTE BW': 'SLIP ON CAP BW',
            r'SLIP ON SLIP ON CAP BW': 'SLIP ON CAP BW',
            r'SLIP ON CAP BW FULL BLACK': 'SLIP ON CAP FULL BLACK',
            r'SLIP ON SLIP ON CAP FULL BLACK': 'SLIP ON CAP FULL BLACK',
            r'SLIP ON CAP FULL BLACK FULL BLACK': 'SLIP ON CAP FULL BLACK',
            r'SLIP ON CAP FULL BLACK FULLBLACK': 'SLIP ON CAP FULL BLACK',
            r'\bSKATE LOAFER FULL BLACK\b': 'SLIP ON SKATE LOAFER FULL BLACK',
            r'\bSLIP ON SLIP ON SKATE LOAFER FULL BLACK\b': 'SLIP ON SKATE LOAFER FULL BLACK',

            # Standarisasi Serio
            r'SERIO LOWPRO RACING RED': 'SERIO LOW PRO RED',
            r'SERIO SUPER LOW PRO RED': 'SERIO LOW PRO RED',
            r'SERIO SUPER LOWPRO RACING RED': 'SERIO LOW PRO RED',
            r'SERIO LOWPRO RED': 'SERIO LOW PRO RED',
            r'SERIO SUPER LOW PRO': 'SERIO LOW PRO RED',
            r'SERIO LOWPRO BW': 'SERIO LOW PRO BW',
            r'SERIO SUPER LOWPRO BW': 'SERIO LOW PRO BW',

            # Standarisasi KAOS KAKI
            r'KAOS KAKI.*(HITAM\s*\+\s*PUTIH|PUTIH\s*\+\s*HITAM|MIX|BUNDLE).*': 'KAOS KAKI VANS MIX',
            r'KAOS KAKI\s*(VANS\s*)?PUTIH': 'KAOS KAKI VANS WHITE',
            r'KAOS KAKI WHITE VANS': 'KAOS KAKI VANS WHITE',
            r'KAOS KAKI VANS WHITE VANS': 'KAOS KAKI VANS WHITE',
            r'KAOS KAKI\s*(VANS\s*)?HITAM': 'KAOS KAKI VANS BLACK',
            r'KAOS KAKI VANS BLACK VANS': 'KAOS KAKI VANS BLACK',

            # Standarisasi Singkatan Umum
            r'\bAUTH\b': 'AUTHENTIC',
            r'\bOLDSKOOL\b': 'OS',
            r'\bOLD SKOOL\b': 'OS',
            r'\bSO\b': 'SLIP ON',
            r'\bBB\b': 'BLACK BLACK',
            r'\bBIRKEN STOCK\b': 'BIRKENSTOCK',
            r'CHECKERBOARD': 'CHK',
            r'CHEKERBOARD': 'CHK',
            r'TRANSPARANTT': 'TRANSPARANT',

            # Standarisasi Spasi & Typo
            r'\bSLING BAG\b': 'SLINGBAG',
            r'\bMULTI COLOR\b': 'MULTICOLOR',
            r'\bANAEIM\b': 'ANAHEIM',
            r'SLINGBAG TRANSPARANTT': 'SLINGBAG TRANSPARANT',
            r'\bERA BISTO GREEN\b': 'ERA BISTRO GREEN',

            # Standarisasi Warna
            r'FULLBLACK': 'FULL BLACK',
            r'ALL BLACK': 'FULL BLACK',
            r'ALLBLACK': 'FULL BLACK',
            r'\bHITAM\b': 'BLACK',
            r'\bPUTIH\b': 'WHITE',

            # Standarisasi Bag
            r'\bTAS WHITE\b': 'TOTEBAG VANS WHITE',
            r'VANS TOTEBAG BLACK': 'TOTEBAG VANS BLACK',
            r'TOTEBAG BLACK': 'TOTEBAG VANS BLACK',
            r'VANS TOGEBAG BLACK': 'TOTEBAG VANS BLACK',
            r'SLINGBAG BLACK POLOS': 'SLINGBAG BLACK',
            r'SLINGBAG AP NEON \.\.\.': 'SLINGBAG AP NEON',
            r'SLINGBAG CHK BLACK WHITE': 'SLINGBAG CHK BW',
            r'SLINGBAG TRANSPARAN': 'SLINGBAG TRANSPARANT',
            r'BACKPACK REAL M': 'BACKPACK REALM',
            r'BACKPACK VANS REAL M': 'BACKPACK REALM',
            r'BACKPACK VANS REALM': 'BACKPACK REALM',
            r'TAS VANS V FONT': 'BACKPACK V FONT',
            r'BACKPACK LOGO V FONT': 'BACKPACK V FONT',
            r'BACKPACK VANS VFONT': 'BACKPACK V FONT',
            r'TAS VANS REALM': 'BACKPACK REALM',
            r'BACKPACK REALM LOGO': 'BACKPACK REALM',
            r'BACKPACK REAL M LOGO': 'BACKPACK REALM',
            r'BAGPACK REAL M': 'BACKPACK REALM',
            r'VANS BACKPACK BLK CHK': 'BACKPACK CHK BLACK',
            r'VANS BACKPACK BLACK CHK': 'BACKPACK CHK BLACK',
            r'BAGPACK BLACK CHK': 'BACKPACK CHK BLACK',
            r'BACKPACK VANS CHK BLK': 'BACKPACK CHK BLACK',
            r'BAGPACK LEOPARD': 'BACKPACK LEOPARD',
            r'TAS RANSEL': 'BACKPACK',
            r'DUFFLEBAG BLACK CHK': 'DUFFLEBAG CHK BLACK',
            r'VANS DUFFLEBAG BLACK CHK':'DUFFLEBAG CHK BLACK',
        }

        for pattern, replacement in typo_map.items():
            temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.replace(pattern, replacement, regex=True)

        # Menghapus simbol-simbol pengganggu
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].apply(lambda x: re.sub(r'[?~#*%^&()\[\]{}/\\;<>!,`_=+@\-\.]', ' ', str(x)))

        # Menghapus seluruh jenis angka tunggal atau ukuran di ujung akhir teks nama produk
        for _ in range(2):
            temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.replace(r'\s\d+\s*$', '', regex=True)

        # Pembersihan spasi ganda dilakukan di akhir agar menangani efek samping regex sebelumnya
        temp_df['PRODUCT_NAME'] = temp_df['PRODUCT_NAME'].str.replace(r'\s+', ' ', regex=True).str.strip()

    return temp_df.dropna(subset=['DATE'])

# ==========================================
# USE CASE: LOGIN & LOGOUT
# ==========================================
from werkzeug.security import check_password_hash

@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            "SELECT * FROM users WHERE username = %s",
            (username,)
        )
        user = cursor.fetchone()

        cursor.close()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['loggedin'] = True
            session['username'] = user['username']
            session['role'] = user['role']

            return redirect(url_for('dashboard'))

        flash('Kombinasi Username & Password tidak ditemukan!', 'danger')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

import datetime

# ====================================================================
# USE CASE: DASHBOARD UTAMA (OWNER & SELLER PANEL) 
# ====================================================================
@app.route('/dashboard')
def dashboard():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
    
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True, buffered=True)
    
    import datetime as dt  
    
    
    nama_bulan_id = {
        1: "Januari", 2: "Februari", 3: "Maret", 4: "April", 
        5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus", 
        9: "September", 10: "Oktober", 11: "November", 12: "Desember"
    }
    
    # ----------------------------------------------------------------
    # KONDISI LOGIKA UNTUK ROLE: OWNER
    # ----------------------------------------------------------------
    if session['role'] == 'OWNER':
        cursor.execute("SELECT DISTINCT store_name FROM transaksi_bulanan WHERE store_name IS NOT NULL AND store_name != ''")
        daftar_toko = cursor.fetchall()
        
        selected_store = request.args.get('store')
        if not selected_store and daftar_toko:
            selected_store = daftar_toko[0]['store_name']
            
        cursor.execute("SELECT COUNT(DISTINCT store_name) AS total FROM transaksi_bulanan WHERE store_name IS NOT NULL AND store_name != ''")
        total_cabang = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(DISTINCT product_name) AS total FROM rekomendasi_stok")
        total_produk = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(*) AS total FROM transaksi_bulanan")
        total_rows = cursor.fetchone()['total']
        
        # 1. Mengambil Tren Penjualan Riil vs Prediksi Historis Asli (Menggunakan monthly_forecast)
        cursor.execute("""
            SELECT 
                DATE_FORMAT(t.date_transaksi, '%Y-%m') AS link_bulan,
                DATE_FORMAT(t.date_transaksi, '%b %Y') AS nama_bulan, 
                SUM(t.qty) AS total_terjual,
                COALESCE(l.total_prediksi, 0) AS total_prediksi_asli
            FROM transaksi_bulanan t
            LEFT JOIN (
                SELECT periode_forecast, SUM(monthly_forecast) AS total_prediksi
                FROM log_rekomendasi_stok
                GROUP BY periode_forecast
            ) l ON DATE_FORMAT(t.date_transaksi, '%Y-%m') = l.periode_forecast
            WHERE t.store_name IS NOT NULL AND t.store_name != ''
            GROUP BY YEAR(t.date_transaksi), MONTH(t.date_transaksi)
            ORDER BY MIN(t.date_transaksi) ASC
        """)
        tren_raw = cursor.fetchall()
        
        labels_evaluasi = [row['nama_bulan'] for row in tren_raw]
        values_aktual = [int(row['total_terjual']) for row in tren_raw]
        values_prediksi = [int(row['total_prediksi_asli']) if row['total_prediksi_asli'] > 0 else None for row in tren_raw]
        
        # 2. Ambil Total Hasil Prediksi Global untuk Bulan Depan (Menggunakan monthly_forecast)
        cursor.execute("SELECT SUM(monthly_forecast) AS total_global_ramalan FROM rekomendasi_stok")
        ramalan_global_raw = cursor.fetchone()
        prediksi_global_bulan_depan = int(ramalan_global_raw['total_global_ramalan']) if ramalan_global_raw['total_global_ramalan'] else 0

        # 3. Injeksi Titik Masa Depan ke Grafik Owner 
        if tren_raw:
            last_date_str = tren_raw[-1]['link_bulan'] + "-01"
            last_date = dt.datetime.strptime(last_date_str, "%Y-%m-%d")
            
            if last_date.month == 12:
                next_month = dt.datetime(last_date.year + 1, 1, 1)
            else:
                next_month = dt.datetime(last_date.year, last_date.month + 1, 1)
                
            label_bulan_depan_owner = next_month.strftime('%b %Y')
            
            labels_evaluasi.append(label_bulan_depan_owner)
            values_aktual.append(None)  
            values_prediksi.append(prediksi_global_bulan_depan)  

        cursor.execute("""
            SELECT store_name, COUNT(DISTINCT product_name) AS total_item, MAX(monthly_forecast) AS max_prediksi 
            FROM rekomendasi_stok WHERE store_name IS NOT NULL AND store_name != '' GROUP BY store_name
        """)
        ringkasan_toko = cursor.fetchall()

        cursor.close()
        conn.close()

        return render_template(
            'dashboard_owner.html', 
            daftar_toko=daftar_toko, selected_store=selected_store, total_cabang=total_cabang,
            total_produk=total_produk, total_rows=total_rows, ringkasan_toko=ringkasan_toko,
            labels_evaluasi=labels_evaluasi, values_aktual=values_aktual, values_prediksi=values_prediksi
        )
    
    # ----------------------------------------------------------------
    # KONDISI LOGIKA UNTUK ROLE: ADMIN SELLER
    # ----------------------------------------------------------------
    elif session['role'] == 'ADMIN SELLER':
        nama_user = session.get('username', '').lower()
        nama_toko_user = session.get('assigned_store')
        
        if not nama_toko_user:
            if 'overview' in nama_user: nama_toko_user = 'OVERVIEW'
            elif 'kicksign' in nama_user: nama_toko_user = 'KICKSIGN'
            elif 'ozakazik' in nama_user: nama_toko_user = 'OZAKAZIK'
            elif 'vault' in nama_user: nama_toko_user = 'VAULT'
            elif 'gugug' in nama_user: nama_toko_user = 'GUGUG'
            elif 'wild' in nama_user: nama_toko_user = 'WILD'
            else: nama_toko_user = 'FUNKSION'
        
        nama_toko_user = nama_toko_user.upper()
        
        cursor.execute("SELECT COUNT(DISTINCT product_name) AS total FROM rekomendasi_stok WHERE UPPER(store_name) = %s", (nama_toko_user,))
        total_produk = cursor.fetchone()['total']
        
        cursor.execute("SELECT COUNT(*) AS total FROM transaksi_bulanan WHERE UPPER(store_name) = %s", (nama_toko_user,))
        total_rows = cursor.fetchone()['total']

        # 1. Ambil Penjualan Riil vs Prediksi Historis Khusus Toko Terkait (Menggunakan monthly_forecast)
        cursor.execute("""
            SELECT 
                DATE_FORMAT(t.date_transaksi, '%Y-%m') AS link_bulan,
                DATE_FORMAT(t.date_transaksi, '%b %Y') AS nama_bulan, 
                SUM(t.qty) AS total_terjual,
                COALESCE(l.total_prediksi, 0) AS total_prediksi_asli
            FROM transaksi_bulanan t
            LEFT JOIN (
                SELECT periode_forecast, store_name, SUM(monthly_forecast) AS total_prediksi
                FROM log_rekomendasi_stok
                GROUP BY periode_forecast, store_name
            ) l ON DATE_FORMAT(t.date_transaksi, '%Y-%m') = l.periode_forecast AND UPPER(t.store_name) = UPPER(l.store_name)
            WHERE UPPER(t.store_name) = %s
            GROUP BY YEAR(t.date_transaksi), MONTH(t.date_transaksi)
            ORDER BY MIN(t.date_transaksi) ASC
        """, (nama_toko_user,))
        tren_raw_seller = cursor.fetchall()
        
        labels_seller = [row['nama_bulan'] for row in tren_raw_seller]
        values_aktual = [int(row['total_terjual']) for row in tren_raw_seller]
        values_prediksi = [int(row['total_prediksi_asli']) if row['total_prediksi_asli'] > 0 else None for row in tren_raw_seller]
        
        # 2. Ambil Prediksi Bulan Depan Toko Terkait (Menggunakan monthly_forecast)
        cursor.execute("SELECT SUM(monthly_forecast) AS total_prediksi FROM rekomendasi_stok WHERE UPPER(store_name) = %s", (nama_toko_user,))
        prediksi_raw = cursor.fetchone()
        prediksi_bulan_depan = int(prediksi_raw['total_prediksi']) if prediksi_raw['total_prediksi'] else 0
        
        # 3. Injeksi Titik Masa Depan ke Grafik Seller 
        if tren_raw_seller:
            last_date_str = tren_raw_seller[-1]['link_bulan'] + "-01"
            last_date = dt.datetime.strptime(last_date_str, "%Y-%m-%d")
            
            if last_date.month == 12:
                next_month = dt.datetime(last_date.year + 1, 1, 1)
            else:
                next_month = dt.datetime(last_date.year, last_date.month + 1, 1)
            
            
            label_bulan_depan_seller = next_month.strftime('%b %Y')
            
            labels_seller.append(label_bulan_depan_seller)
            values_aktual.append(None)  
            values_prediksi.append(prediksi_bulan_depan)  
        
        cursor.close()
        conn.close()
        
        return render_template(
            'dashboard_seller.html',
            store_name=nama_toko_user, total_produk=total_produk, total_rows=total_rows,
            labels_seller=labels_seller, values_aktual=values_aktual, values_prediksi=values_prediksi
        )


# ====================================================================
# USE CASE: MANAJEMEN HAK AKSES PENGGUNA (OWNER ONLY)
# ====================================================================
@app.route('/kelola-akses', methods=['GET', 'POST'])
def kelola_akses():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
    
    if session.get('role') != 'OWNER':
        flash('Laman ini hanya dapat diakses oleh tingkat otoritas OWNER.', 'danger')
        return redirect(url_for('dashboard'))
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True, buffered=True)
    
    if request.method == 'POST':
        username = request.submit.form.get('username') or request.form.get('username')
        password = request.form.get('password')
        role = request.form.get('role')
        assigned_store = request.form.get('assigned_store')
        
        if assigned_store:
            assigned_store = assigned_store.strip().upper()
        else:
            assigned_store = None
            
        if role == 'OWNER':
            assigned_store = None
            
        cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(%s)", (username,))
        existing_user = cursor.fetchone()

        hashed_password = generate_password_hash(password)
        
        if existing_user:
            flash(f"Gagal mendaftarkan akun. Username '{username}' sudah digunakan oleh pengguna lain.", "danger")
        else:
            cursor.execute("""
                INSERT INTO users (username, password, role, assigned_store) 
                VALUES (%s, %s, %s, %s)
            """, (username, hashed_password, role, assigned_store))
            conn.commit()
            flash(f"Akun pengguna '{username}' berhasil didaftarkan ke dalam sistem.", "success")
            
        cursor.close()
        conn.close()
        return redirect(url_for('kelola_akses'))
        
    cursor.execute("SELECT id, username, role, assigned_store FROM users ORDER BY assigned_store ASC, username ASC")
    users = cursor.fetchall()
    
    cursor.close()
    conn.close()
    return render_template('kelola_akses.html', users=users)

@app.route('/kelola-akses/edit/<int:id>', methods=['POST'])
def edit_akses(id):
    if 'loggedin' not in session or session.get('role') != 'OWNER':
        return redirect(url_for('login'))
        
    username = request.form.get('username')
    role = request.form.get('role')
    assigned_store = request.form.get('assigned_store')
    password = request.form.get('password')
    
    if assigned_store:
        assigned_store = assigned_store.strip().upper()
    else:
        assigned_store = None
        
    if role == 'OWNER':
        assigned_store = None
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True, buffered=True)
    
    if password and password.strip():
        hashed_password = generate_password_hash(password)
    
        cursor.execute("""
            UPDATE users
            SET username=%s,
                password=%s,
                role=%s,
                assigned_store=%s
            WHERE id=%s
        """, (
            username,
            hashed_password,
            role,
            assigned_store,
            id
        ))
    else:
        cursor.execute("""
            UPDATE users 
            SET username = %s, role = %s, assigned_store = %s 
            WHERE id = %s
        """, (username, role, assigned_store, id))
        
    conn.commit()
    cursor.close()
    conn.close()
    flash(f"Informasi data akses akun pengguna berhasil diperbarui.", "success")
    return redirect(url_for('kelola_akses'))

@app.route('/kelola-akses/delete/<int:id>')
def delete_akses(id):
    if 'loggedin' not in session or session.get('role') != 'OWNER':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True, buffered=True)
    
    cursor.execute("SELECT username, role FROM users WHERE id = %s", (id,))
    target_user = cursor.fetchone()
    
    if target_user:
        if target_user['role'] == 'OWNER' or target_user['username'] == session['username']:
            flash("Otoritas tertinggi akun OWNER dilindungi, proses penghapusan ditolak.", "danger")
        else:
            cursor.execute("DELETE FROM users WHERE id = %s", (id,))
            conn.commit()
            flash(f"Akun pengguna '{target_user['username']}' telah dihapus dari sistem secara permanen.", "success")
            
    cursor.close()
    conn.close()
    return redirect(url_for('kelola_akses'))

# ==========================================
# USE CASE: UPLOAD DATA TRANSAKSI BULANAN 
# ==========================================
@app.route('/upload-transaksi', methods=['GET', 'POST'])
def upload_transaksi():
    if 'loggedin' not in session or session['role'] != 'ADMIN SELLER':
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    
    cursor = conn.cursor(dictionary=True, buffered=True)
    
    # Mengambil data cabang yang menjadi hak akses milik Admin Seller ini
    cursor.execute("SELECT assigned_store FROM users WHERE username = %s", (session['username'],))
    user_info = cursor.fetchone()
    store_akses = user_info['assigned_store'] if user_info else None

    if request.method == 'POST':
        if 'file_excel' not in request.files:
            flash('Tidak ada berkas file yang dipilih!', 'error')
            return redirect(request.url)
            
        file = request.files['file_excel']
        if file.filename == '':
            flash('Nama berkas file kosong!', 'error')
            return redirect(request.url)
            
        if file:
            try:
                # 1. Membaca file excel atau csv asli dari komputer
                df_mentah = pd.read_excel(file) if file.filename.endswith(('.xlsx', '.xls')) else pd.read_csv(file)
                
                # 2. PROSES UTAMA: menjalankan semua regex, standarisasi, dan pembersihan simbol total
                df_clean = clean_vans_data(df_mentah)
                
                # Memastikan nama kolom hasil df_clean diubah ke uppercase 
                df_clean.columns = [str(col).upper().strip() for col in df_clean.columns]
                
                # VALIDASI SINKRONISASI TEMPLATE (Menggunakan df_clean)
                required_cols = ['DATE', 'STORE_ID', 'STORE_NAME', 'PRODUCT_NAME', 'QTY', 'SIZE', 'PRICE', 'SUPPLIER']
                if not all(col in df_clean.columns for col in required_cols):
                    flash('Format file ditolak! Kolom berkas Excel Anda tidak sesuai dengan template master.', 'error')
                    return redirect(request.url)
                
                # Validasi Hak Akses Cabang (Menggunakan df_clean)
                toko_di_excel = [str(t).upper().strip() for t in df_clean['STORE_NAME'].dropna().unique()]
                if store_akses:
                    store_akses_clean = str(store_akses).upper().strip()
                    if store_akses_clean not in toko_di_excel:
                        flash(f'Gagal! Anda hanya diizinkan untuk mengupload data transaksi milik toko {store_akses}.', 'error')
                        return redirect(request.url)
                else:
                    flash('Gagal! Akun Anda belum memiliki pengaturan hak akses toko di database.', 'error')
                    return redirect(request.url)            
                
                
                df_clean['DATE'] = pd.to_datetime(df_clean['DATE'], errors='coerce')
                
                # Ekstraksi otomatis Periode Bulan dari baris pertama dokumen (Menggunakan df_clean)
                first_valid_date = df_clean['DATE'].dropna().iloc[0]
                periode_bulan = first_valid_date.strftime('%B %Y').upper()
                
                # ------------------------------------------------------------------
                # PROSES ANTI-DUPLIKAT (Ganti data jika mengupload bulan yang sama)
                # ------------------------------------------------------------------
                cursor.execute("""
                    SELECT id FROM upload_history 
                    WHERE store_name = %s AND periode_bulan = %s
                """, (store_akses, periode_bulan))
                duplikat = cursor.fetchone()
                
                if duplikat:
                    # Ambil string format "YYYY-MM" untuk query range tanggal transaksi bulanan
                    tahun_bulan_str = first_valid_date.strftime('%Y-%m')
                    
                    # Hapus data transaksi lama pada bulan dan cabang tersebut di tabel utama
                    cursor.execute("""
                        DELETE FROM transaksi_bulanan 
                        WHERE store_name = %s AND date_transaksi LIKE %s
                    """, (store_akses, f"{tahun_bulan_str}%"))
                    
                    # Hapus log history lama
                    cursor.execute("""
                        DELETE FROM upload_history 
                        WHERE store_name = %s AND periode_bulan = %s
                    """, (store_akses, periode_bulan))
                    
                    conn.commit()
                # ------------------------------------------------------------------
                
                total_rows = 0
                
                # 3. LOOPING DARI DF_CLEAN YANG SUDAH 100% BERSIH TOTAL
                for index, row in df_clean.iterrows():
                    # Format tanggal langsung diambil dari objek datetime kolom DATE hasil clean_vans_data
                    if pd.isna(row['DATE']):
                        continue
                        
                    date_transaksi = row['DATE'].strftime('%Y-%m-%d')
                        
                    store_name = str(row['STORE_NAME']).strip()
                    product_name = str(row['PRODUCT_NAME']).strip()
                    qty = int(row['QTY'])
                    size = str(row['SIZE']).strip()
                    price = int(row['PRICE'])
                    
                    # Proses tambahan untuk standarisasi Supplier
                    raw_supplier = str(row['SUPPLIER']).upper().replace('$', '').strip()
                    if 'AMMARUL' in raw_supplier:
                        supplier = 'AMR'
                    elif 'FUTURA' in raw_supplier or 'FUTURISTIC' in raw_supplier:
                        supplier = 'FTR'
                    else:
                        supplier = raw_supplier
                        
                    # Eksekusi insert data super bersih ke dalam database MySQL
                    cursor.execute("""
                        INSERT INTO transaksi_bulanan (date_transaksi, store_name, product_name, qty, size, price, supplier)
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """, (date_transaksi, store_name, product_name, qty, size, price, supplier))
                    
                    total_rows += 1
                
                # Menyimpan Log Ringkasan Baru ke Tabel Upload History
                cursor.execute("""
                    INSERT INTO upload_history (username, store_name, file_name, periode_bulan, total_rows)
                    VALUES (%s, %s, %s, %s, %s)
                """, (session['username'], store_akses, file.filename, periode_bulan, total_rows))
                
                conn.commit()
                
                if duplikat:
                    flash(f'Berkas transaksi {periode_bulan} sebelumnya telah dihapus dan digantikan dengan berkas yang baru. Data berhasil diperbarui!', 'success')
                else:
                    flash(f'Berkas transaksi {periode_bulan} berhasil diunggah, disimpan ke database, dan dicatat pada histori sistem!', 'success')
                    
            except Exception as e:
                conn.rollback()
                flash(f'Gagal memproses berkas file: {str(e)}', 'error')

    # Mengambil log histori upload berkas khusus milik Admin Seller terkait untuk ditampilkan 
    cursor.execute("""
        SELECT id, upload_date, username, store_name, file_name, periode_bulan, total_rows 
        FROM upload_history 
        WHERE store_name = %s 
        ORDER BY upload_date DESC
    """, (store_akses,))
    history_data = cursor.fetchall()
    
    cursor.close()
    conn.close()
    return render_template('upload_transaksi.html', history=history_data, store_akses=store_akses)

# ==========================================
# PANEL HISTORI GLOBAL (OWNER & ADMIN SELLER)
# ==========================================
@app.route('/history')
def history_panel():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    # OWNER: melihat riwayat akumulasi dari seluruh cabang toko
    if session['role'] == 'OWNER':
        # 1. Mengambil seluruh riwayat unggahan berkas berkala
        cursor.execute("SELECT * FROM upload_history ORDER BY upload_date DESC")
        upload_hist = cursor.fetchall()
        
        # 2. Mengambil ringkasan riwayat data rekomendasi yang berhasil di-generate sistem
        cursor.execute("""
            SELECT store_name, COUNT(*) as total_item, MAX(monthly_forecast) as max_prediksi 
            FROM rekomendasi_stok 
            GROUP BY store_name
        """)
        rec_hist = cursor.fetchall()
        
    # ADMIN SELLER: Dibatasi hanya melihat riwayat aktivitas miliknya sendiri
    else:
        cursor.execute("SELECT assigned_store FROM users WHERE username = %s", (session['username'],))
        user_info = cursor.fetchone()
        store_akses = user_info['assigned_store'] if user_info else None
        
        # 1. Riwayat unggahan berkas miliknya
        cursor.execute("SELECT * FROM upload_history WHERE store_name = %s ORDER BY upload_date DESC", (store_akses,))
        upload_hist = cursor.fetchall()
        
        # 2. Riwayat data rekomendasi terhitung milik tokonya
        cursor.execute("""
            SELECT store_name, COUNT(*) as total_item, MAX(monthly_forecast) as max_prediksi 
            FROM rekomendasi_stok 
            WHERE store_name = %s 
            GROUP BY store_name
        """, (store_akses,))
        rec_hist = cursor.fetchall()
        
    cursor.close()
    conn.close()
    
    return render_template('history.html', upload_history=upload_hist, rec_history=rec_hist)

# ==========================================
# USE CASE: GENERATE & LIHAT REKOMENDASI STOK
# ==========================================
@app.route('/rekomendasi', methods=['GET', 'POST'])
def rekomendasi():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    hasil_rekomendasi = []
    toko_terpilih = None
    
    # Ambil assigned_store berdasarkan user yang sedang login
    cursor.execute("SELECT assigned_store FROM users WHERE username = %s", (session['username'],))
    user_info = cursor.fetchone()
    
    # Ambil filter cabang dari parameter URL khusus untuk Owner jika ada
    cabang_filter = request.args.get('cabang')
    
    if session.get('role') == 'ADMIN SELLER':
        toko_terpilih = user_info['assigned_store'] if user_info else None
    elif session.get('role') == 'OWNER' and cabang_filter:
        toko_terpilih = cabang_filter
    
    # Admin Seller mengeksekusi tombol "Generate Prediksi"
    if request.method == 'POST':
        # Proteksi Keamanan: Hanya ADMIN SELLER yang boleh memicu kalkulasi
        if session.get('role') != 'ADMIN SELLER':
            flash('Akses ditolak! Hanya Admin Seller yang dapat memicu kalkulasi rekomendasi baru.', 'error')
            return redirect(url_for('rekomendasi'))
            
        try:
            # Tarik riwayat transaksi milik toko terkait untuk perhitungan algoritma
            cursor.execute("SELECT date_transaksi as date, product_name, size, qty FROM transaksi_bulanan WHERE store_name = %s", (toko_terpilih,))
            data_db = cursor.fetchall()
            
            if data_db:
                df_toko = pd.DataFrame(data_db)
                df_toko['date'] = pd.to_datetime(df_toko['date'])
                df_toko['qty'] = df_toko['qty'].astype(int)
                
                # -----------------------------------------------------------------
                # LOGIKA: SERAGAMKAN SIZE & ANTISIPASI DATA CACAT / AKSESORIS MENJADI 'OS'
                # -----------------------------------------------------------------
                def clean_size_value(val):
                    val_str = str(val).replace(',', '.').strip().lower()
                    if val_str in ['nan', 'none', '0', '0.0', ''] or not val_str:
                        return 'OS'
                    try:
                        num = float(val_str)
                        if num % 1 == 0:
                            return str(int(num))
                        else:
                            return str(num)
                    except:
                        return 'OS'

                df_toko['size'] = df_toko['size'].apply(clean_size_value)
                # -----------------------------------------------------------------
                
                # Bersihkan data lama milik toko terkait agar tidak duplikat
                cursor.execute("DELETE FROM rekomendasi_stok WHERE store_name = %s", (toko_terpilih,))
                
                # Grouping berdasarkan Nama Produk dan Size yang sudah bersih dari eror
                groups = df_toko.groupby(['product_name', 'size'])
                for (product, size), group in groups:
                    # Resample data menjadi mingguan ('W') untuk analisis tren
                    series = group.set_index('date')['qty'].resample('W').sum().fillna(0)
                    series.index.freq = 'W'
                    
                    # --- PREDIKSI HOLT-WINTERS ---
                    if len(series) >= 14:
                        try:
                            model = ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=4)
                            model_fit = model.fit()
                            
                            forecast = model_fit.forecast(4)
                            monthly_forecast = max(0, forecast.sum())
                        except:
                            monthly_forecast = series.mean() * 4
                    else:
                        monthly_forecast = series.mean() * 4
                        
                    # --- PARAMETER MANAJEMEN INVENTARIS ---
                    avg_weekly_sales = series.mean()
                    max_weekly_sales = series.max() if len(series) > 0 else 0
                    lt_weeks = 7 / 7 # Berdasarkan lead_time_days = 7
                    
                    # 1. Safety Stock (SS)
                    safety_stock = (max_weekly_sales - avg_weekly_sales) * lt_weeks
                    if avg_weekly_sales > 0 and math.ceil(safety_stock) < 2:
                        safety_stock = 2.0
                        
                    # 2. Reorder Point (ROP)
                    rop = (avg_weekly_sales * lt_weeks) + safety_stock
                    
                    # 3. Maximum Stock
                    max_stock = 2 * (avg_weekly_sales * lt_weeks) + safety_stock
                    
                    # --- PENYIMPANAN HASIL DENGAN PEMBULATAN KE ATAS (CEIL) ---
                    cursor.execute("""
                        INSERT INTO rekomendasi_stok (store_name, product_name, size, avg_weekly_sales, monthly_forecast, safety_stock, rop, max_stock)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """, (
                        toko_terpilih, 
                        product, 
                        size, 
                        int(math.ceil(avg_weekly_sales)), 
                        int(math.ceil(monthly_forecast)), 
                        int(math.ceil(safety_stock)), 
                        int(math.ceil(rop)), 
                        int(math.ceil(max_stock))
                    ))
                    
                # =================================================================
                # IMPLEMENTASI LOG PERIODE HISTORI 
                # =================================================================
                import datetime as dt  
                
                if not df_toko.empty:
                    last_date_db = df_toko['date'].max()
                    if last_date_db.month == 12:
                        next_month_date = dt.datetime(last_date_db.year + 1, 1, 1)
                    else:
                        next_month_date = dt.datetime(last_date_db.year, last_date_db.month + 1, 1)
                    
                    periode_sekarang = next_month_date.strftime('%Y-%m')
                else:
                    periode_sekarang = dt.datetime.now().strftime('%Y-%m')

                # Bersihkan log periode untuk toko terkait agar tidak terjadi duplikat data
                cursor.execute("DELETE FROM log_rekomendasi_stok WHERE periode_forecast = %s AND store_name = %s", (periode_sekarang, toko_terpilih))

                # Menyalin ringkasan data peramalan terbaru ke log histori
                cursor.execute("""
                    INSERT INTO log_rekomendasi_stok (periode_forecast, store_name, product_name, monthly_forecast)
                    SELECT %s, store_name, product_name, monthly_forecast
                    FROM rekomendasi_stok
                    WHERE store_name = %s
                """, (periode_sekarang, toko_terpilih))
                # =================================================================
                
                conn.commit()
                flash(f'Sukses memproses pemodelan Holt-Winters dan memperbarui perhitungan rekomendasi stok untuk {toko_terpilih}!', 'success')
            else:
                flash(f'Gagal! Belum ada data transaksi bulanan untuk toko {toko_terpilih}.', 'error')
        except Exception as e:
            flash(f'Terjadi kendala saat melakukan perhitungan pemodelan: {str(e)}', 'error')
            return redirect(url_for('rekomendasi'))

    # Mengambil list daftar toko unik untuk drop-down filter milik Owner
    cursor.execute("SELECT DISTINCT store_name FROM rekomendasi_stok")
    daftar_toko = [row['store_name'] for row in cursor.fetchall()]

    # Query penayangan data tabel rekomendasi
    if session.get('role') == 'ADMIN SELLER':
        cursor.execute("SELECT store_name, product_name, size, avg_weekly_sales, monthly_forecast, safety_stock, rop, max_stock FROM rekomendasi_stok WHERE store_name = %s ORDER BY monthly_forecast DESC", (toko_terpilih,))
    else:
        if toko_terpilih:
            cursor.execute("SELECT store_name, product_name, size, avg_weekly_sales, monthly_forecast, safety_stock, rop, max_stock FROM rekomendasi_stok WHERE store_name = %s ORDER BY monthly_forecast DESC", (toko_terpilih,))
        else:
            cursor.execute("""
                SELECT 'OVERALL' as store_name, product_name, size, 
                       SUM(avg_weekly_sales) as avg_weekly_sales, 
                       SUM(monthly_forecast) as monthly_forecast, 
                       SUM(safety_stock) as safety_stock, 
                       SUM(rop) as rop, 
                       SUM(max_stock) as max_stock
                FROM rekomendasi_stok 
                GROUP BY product_name, size 
                ORDER BY monthly_forecast DESC
            """)
            
    raw_hasil = cursor.fetchall()
    
    # -----------------------------------------------------------------
    # PROSES POST-CLEANING: Tampilan Halaman Dashboard
    # -----------------------------------------------------------------
    for row in raw_hasil:
        row_clean = dict(row)
        val_size = str(row_clean.get('size', '')).strip().upper()
        
        if val_size in ['NAN', 'NONE', '0', '0.0', '-'] or not val_size:
            row_clean['size'] = 'OS'
        else:
            try:
                num_size = float(val_size)
                if num_size % 1 == 0:
                    row_clean['size'] = str(int(num_size))
                else:
                    row_clean['size'] = f"{num_size:.1f}"
            except ValueError:
                pass
                
        hasil_rekomendasi.append(row_clean)
    # -----------------------------------------------------------------
        
    cursor.close()
    conn.close()
    
    return render_template(
        'rekomendasi_stok.html', 
        hasil_rekomendasi=hasil_rekomendasi, 
        daftar_toko=daftar_toko, 
        toko_terpilih=toko_terpilih
    )

# ==========================================
# USE CASE EXTEND: DOWNLOAD REKOMENDASI
# ==========================================
@app.route('/download_laporan')
def download_laporan():
    if 'loggedin' not in session:
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    
    # Ambil parameter cabang dari URL
    cabang_filter = request.args.get('cabang')
    
    # Inisialisasi variabel untuk nama file dinamis
    nama_cabang_file = "OVERVIEW"
    is_overall = False
    
    # Logic query yang sama dengan tampilan tabel agar datanya sinkron
    if session.get('role') == 'ADMIN SELLER':
        cursor.execute("SELECT assigned_store FROM users WHERE username = %s", (session['username'],))
        user_info = cursor.fetchone()
        toko_target = user_info['assigned_store'] if user_info else None
        
        if toko_target:
            nama_cabang_file = toko_target.upper()
            
        cursor.execute("""
            SELECT store_name, product_name, size, avg_weekly_sales, monthly_forecast, safety_stock, rop, max_stock 
            FROM rekomendasi_stok 
            WHERE store_name = %s 
            ORDER BY monthly_forecast DESC
        """, (toko_target,))
    else:
        if cabang_filter and cabang_filter != 'None' and cabang_filter != '':
            nama_cabang_file = cabang_filter.upper()
            cursor.execute("""
                SELECT store_name, product_name, size, avg_weekly_sales, monthly_forecast, safety_stock, rop, max_stock 
                FROM rekomendasi_stok 
                WHERE store_name = %s 
                ORDER BY monthly_forecast DESC
            """, (cabang_filter,))
        else:
            # QUERY AGREGASI: Menyamakan dengan logika tampilan OVERALL milik Owner
            nama_cabang_file = "OVERALL"
            is_overall = True
            cursor.execute("""
                SELECT 'OVERALL' as store_name, product_name, size, 
                       SUM(avg_weekly_sales) as avg_weekly_sales, 
                       SUM(monthly_forecast) as monthly_forecast, 
                       SUM(safety_stock) as safety_stock, 
                       SUM(rop) as rop, 
                       SUM(max_stock) as max_stock
                FROM rekomendasi_stok 
                GROUP BY product_name, size 
                ORDER BY monthly_forecast DESC
            """)
            
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    
    if not rows:
        flash("Tidak ada data untuk diunduh.", "error")
        return redirect(url_for('rekomendasi'))
        
    # -----------------------------------------------------------------
    # PROSES CLEANING DAN PENYELARASAN DATA SIZE 
    # -----------------------------------------------------------------
    cleaned_rows = []
    for row in rows:
        row_clean = dict(row)
        val_size = str(row_clean.get('size', '')).strip().upper()
        
        if val_size in ['NAN', 'NONE', '0', '0.0', '-'] or not val_size:
            row_clean['size'] = 'OS'
        else:
            try:
                num_size = float(val_size)
                if num_size % 1 == 0:
                    row_clean['size'] = str(int(num_size))
                else:
                    row_clean['size'] = f"{num_size:.1f}"
            except ValueError:
                pass
        cleaned_rows.append(row_clean)
    # -----------------------------------------------------------------
        
    df_download = pd.DataFrame(cleaned_rows)
    
    # Sesuaikan urutan dan nama kolom dengan data hasil query (Tanpa kolom ID)
    df_download = df_download[[
        'store_name', 'product_name', 'size', 
        'avg_weekly_sales', 'monthly_forecast', 'safety_stock', 'rop', 'max_stock'
    ]]
    
    df_download.columns = [
        'Nama Toko', 'Nama Produk', 'Size', 
        'Avg Mingguan', 'Monthly Forecast', 'Safety Stock', 'ROP', 'Max Stock'
    ]
    
    # Menggunakan BytesIO untuk menangani stream data
    output = io.BytesIO()
    # utf-8-sig agar karakter di Excel tidak berantakan
    df_download.to_csv(output, index=False, sep=';', encoding='utf-8-sig')
    output.seek(0)
    
    # Membuat nama file dinamis tanpa spasi untuk keamanan header HTTP
    filename = f"Rekomendasi_Stok_{nama_cabang_file.replace(' ', '_')}.csv"
    
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("FLASK_PORT", 5001)),
        debug=os.getenv("FLASK_DEBUG", "False") == "True"
    )