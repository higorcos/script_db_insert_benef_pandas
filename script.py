import pandas as pd
import numpy as np
import re
from sqlalchemy import create_engine
import urllib.parse
import os

# --- 1. CONFIGURAÇÕES ---
DB_CONFIG = {
    "usuario": "",
    "senha": "",
    "host": "127.0.0.1",
    "banco": "db_"
}


# --- 2. FUNÇÕES DE UTILIDADE E VALIDAÇÃO ---

def formatar_para_string(serie):
    """Garante que a coluna seja string limpa para o DataFrame."""
    return serie.astype(str).replace(['nan', 'NaN', 'None', '0', '0.0'], np.nan).str.replace(r'\.0$', '', regex=True)


def limpar_documento(serie):
    """Limpa CPF/NIS e completa com zeros à esquerda."""
    s = serie.astype(str).str.replace(r'\.0$', '', regex=True)
    s = s.str.replace(r'\D', '', regex=True)
    s = s.replace(['nan', 'None', '', '0'], np.nan)
    return s.str.zfill(11)


def validar_cpf_vetorizado(serie_cpf):
    """Valida CPFs em massa usando matrizes para performance."""
    cpfs = serie_cpf.fillna('00000000000')
    invalidos_basicos = (cpfs.str.len() != 11) | cpfs.str.match(r'^(\d)\1{10}$')
    df_digits = cpfs.str.extractall(r'(\d)').unstack().astype(int)
    df_digits.columns = range(11)

    soma1 = (df_digits.iloc[:, :9] * np.array([10, 9, 8, 7, 6, 5, 4, 3, 2])).sum(axis=1)
    dig1 = ((soma1 * 10) % 11) % 10

    soma2 = (df_digits.iloc[:, :10] * np.array([11, 10, 9, 8, 7, 6, 5, 4, 3, 2])).sum(axis=1)
    dig2 = ((soma2 * 10) % 11) % 10

    validos = (dig1 == df_digits[9]) & (dig2 == df_digits[10])
    return validos & (~invalidos_basicos) & (serie_cpf.notna())


def formatar_endereco(row):
    """Monta o endereço no formato de string longa."""
    partes = []
    tipo = str(row.get('d.nom_tip_logradouro_fam', '')).strip().upper()
    nome = str(row.get('d.nom_logradouro_fam', '')).strip().upper()
    if tipo in ['NAN', 'NONE', '']: tipo = ""
    if nome in ['NAN', 'NONE', '']: nome = ""
    logradouro_final = nome if nome.startswith(tipo) and tipo != "" else f"{tipo} {nome}".strip()
    if logradouro_final: partes.append(f"LOGRADOURO: {logradouro_final}")
    num_raw = str(row.get('d.num_logradouro_fam', '')).strip().upper().replace('.0', '')
    partes.append(f"NUMERO: {num_raw}" if num_raw not in ['NAN', '0', '', 'NONE'] else "NUMERO: SEM NÚMERO")
    comp_raw = str(row.get('d.des_complemento_fam', '')).strip().upper()
    if comp_raw not in ['', 'NAN', 'NONE', 'SN']: partes.append(f"COMPLEMENTO: {comp_raw}")
    outros = {'COMPLEMENTO ADICIONAL': 'd.des_complemento_adic_fam', 'LOCALIZADO EM': 'd.nom_localidade_fam',
              'MUNICIPIO': 'municipio'}
    for rotulo, col in outros.items():
        v = str(row.get(col, '')).strip().upper()
        if v and v not in ['NAN', 'NONE', 'SN']: partes.append(f"{rotulo}: {v}")
    return "; ".join(partes)


def limpar_e_juntar_tel(ddd, tel):
    def clean(v):
        v = str(v).strip().lower().replace('.0', '')
        return "" if v in ['nan', 'none', '0', ''] else v

    d, t = clean(ddd), clean(tel)
    return f"{d}{t}" if t else None


def formatacao_nome(nome):
    """Sua função personalizada de formatação de nomes."""
    if not isinstance(nome, str): return nome
    nome = ' '.join(nome.strip().split())
    if not nome: return nome
    palavras_minusculas = {'de', 'da', 'do', 'das', 'dos', 'di', 'du', 'e', 'y', 'a', 'o', 'as', 'os', 'em', 'no', 'na',
                           'nos', 'nas', 'por', 'para', 'com', 'sem', 'van', 'von', 'der', 'den', 'el', 'al', 'bin',
                           'binti'}
    romanos = re.compile(r'^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$', re.IGNORECASE)
    prefixos_mc = re.compile(r"^(Mc|Mac)(.+)$", re.IGNORECASE)

    def formatacao_palavra(palavra, is_first):
        if '-' in palavra:
            return '-'.join(formatacao_palavra(p, True) for p in palavra.split('-'))
        if "'" in palavra:
            partes = palavra.split("'", 1)
            return "'".join(formatacao_palavra(p, True) for p in partes)
        palavra_lower = palavra.lower()
        if not is_first and palavra_lower in palavras_minusculas: return palavra_lower
        if romanos.match(palavra): return palavra.upper()
        sufixos = {'jr': 'Jr.', 'sr': 'Sr.', 'jr.': 'Jr.', 'sr.': 'Sr.', 'dr': 'Dr.', 'dr.': 'Dr.', 'dra': 'Dra.',
                   'dra.': 'Dra.', 'prof': 'Prof.', 'prof.': 'Prof.'}
        if palavra_lower in sufixos: return sufixos[palavra_lower]
        mc_match = prefixos_mc.match(palavra)
        if mc_match: return mc_match.group(1).capitalize() + mc_match.group(2).capitalize()
        return palavra.capitalize()

    palavras = nome.split()
    return ' '.join([formatacao_palavra(p, i == 0) for i, p in enumerate(palavras)])


# --- 3. FLUXO A: PROCESSAR LOCAL ---
def processar_dados_locais():
    print(">>> Lendo CSV original...")
    df = pd.read_csv('dados/dados.csv')

    print("Limpando CPFs e NIS...")
    df['cpf_limpo'] = limpar_documento(df['p.num_cpf_pessoa'])
    df['nis_limpo'] = limpar_documento(df['p.num_nis_pessoa_atual'])

    print("Processando endereços por família...")
    df_fam = df.drop_duplicates(subset=['d.cod_familiar_fam']).copy()
    df_fam['endereco_completo'] = df_fam.apply(formatar_endereco, axis=1)
    df_end = pd.DataFrame({
        'cod_ibge': df_fam['cod_ibge'],
        'municipio': df_fam['municipio'],
        'cod_familiar': formatar_para_string(df_fam['d.cod_familiar_fam']),
        'endereco': df_fam['endereco_completo']
    })
    df_end.to_csv('enderecos_limpos.csv', index=False)

    print("Formatando nomes e dados dos beneficiários...")
    # Criamos o DataFrame de beneficiários garantindo os tipos
    df_ben = pd.DataFrame()

    # OPÇÃO ANTERIOR (COMENTADA):
    # df_ben['nome'] = df['p.nom_pessoa'].str.upper()

    # NOVA OPÇÃO COM SUA FUNÇÃO:
    df_ben['nome'] = df['p.nom_pessoa'].apply(formatacao_nome)

    df_ben['cod_familiar'] = formatar_para_string(df['d.cod_familiar_fam'])
    df_ben['cpf'] = df['cpf_limpo']
    df_ben['nis'] = df['nis_limpo']
    df_ben['dt_nas'] = pd.to_datetime(df['p.dta_nasc_pessoa'], errors='coerce').dt.strftime('%Y-%m-%d')
    df_ben['raca_cor'] = formatar_para_string(df['p.cod_raca_cor_pessoa'])
    df_ben['sexo'] = formatar_para_string(df['p.cod_sexo_pessoa'])
    df_ben['identidade_genero'] = formatar_para_string(df['p.ind_tipo_identidade_genero'])
    df_ben['parentesco'] = formatar_para_string(df['p.cod_parentesco_rf_pessoa'])

    print("Tratando telefones...")
    df_ben['telefone'] = df.apply(
        lambda r: limpar_e_juntar_tel(r['d.num_ddd_contato_1_fam'], r['d.num_tel_contato_1_fam']), axis=1)

    print("Salvando beneficiários...")
    df_ben.to_csv('beneficiarios_limpos.csv', index=False)
    print(f">>> Sucesso! CSVs gerados na sua máquina local.")


# --- 4. FLUXO B: IMPORTAR VM ---
def importar_para_vm():
    print(">>> Iniciando Importação na VM (Lotes)...")
    pw = urllib.parse.quote_plus(DB_CONFIG["senha"])
    engine = create_engine(f"mysql+pymysql://{DB_CONFIG['usuario']}:{pw}@{DB_CONFIG['host']}/{DB_CONFIG['banco']}")

    if os.path.exists('beneficiarios_limpos.csv'):
        print("Subindo beneficiários...")
        # FORÇAR DTYPE STR AQUI É O SEGREDO:
        for chunk in pd.read_csv('beneficiarios_limpos.csv', chunksize=5000,
                                 dtype={'cpf': str, 'nis': str, 'cod_familiar': str}):
            chunk.to_sql('tb_lista_beneficiario', con=engine, if_exists='append', index=False)

    for chunk in pd.read_csv('enderecos_limpos.csv', chunksize=5000):
        chunk.to_sql('tb_lista_enderecos_familia', con=engine, if_exists='append', index=False)
    print(">>> Importação concluída!")


if __name__ == "__main__":
    # Primeiro rode localmente
    #processar_dados_locais()
    # Depois na VM, comente o de cima e descomente o de baixo
    importar_para_vm()