"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                     TP2 - SCRIPT MASTER D'EXÉCUTION                          ║
║            Implémentation et Déploiement des Modèles de ML                   ║
║                                                                              ║
║  Ce script exécute automatiquement les Parties 1 et 2 du TP                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import subprocess
import sys
import time
from datetime import datetime

def print_header(text):
    """Affiche un en-tête formaté"""
    print("\n" + "=" * 80)
    print(text.center(80))
    print("=" * 80 + "\n")

def print_section(text):
    """Affiche une section formatée"""
    print("\n" + "-" * 80)
    print(text)
    print("-" * 80 + "\n")

def run_script(script_name, description):
    """Exécute un script Python et mesure le temps d'exécution"""
    print_section(f"EXÉCUTION: {description}")
    print(f"📝 Script: {script_name}")
    print(f"⏱️  Début: {datetime.now().strftime('%H:%M:%S')}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"\n✅ {description} terminée avec succès!")
        print(f"⏱️  Durée: {elapsed_time:.2f} secondes ({elapsed_time/60:.2f} minutes)")
        
        return True, elapsed_time
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERREUR lors de l'exécution de {script_name}")
        print(f"Code d'erreur: {e.returncode}")
        return False, 0

def main():
    """Fonction principale"""
    print_header("TP2 - IMPLÉMENTATION ET DÉPLOIEMENT DES MODÈLES DE ML")
    
    print("📚 Ce script va exécuter automatiquement:")
    print("   1️⃣  Partie 1: Classification sur Census Dataset")
    print("   2️⃣  Partie 2: Régression sur Auto-MPG Dataset")
    print("   3️⃣  Partie 3: Régression sur House Prices Dataset")
    print("\n⚠️  Attention: L'exécution complète peut prendre plusieurs minutes!")
    print("⏱️  Estimation: 10-25 minutes selon votre machine\n")
    
    input("Appuyez sur ENTRÉE pour commencer...")
    
    total_start_time = time.time()
    results = {}
    
    # Exécution Partie 1
    success1, time1 = run_script(
        "partie1_classification.py",
        "Partie 1 - Classification (Census Dataset)"
    )
    results['Partie 1'] = {'success': success1, 'time': time1}
    
    if not success1:
        print("\n⚠️  La Partie 1 a échoué. Voulez-vous continuer? (o/n)")
        response = input().lower()
        if response != 'o':
            return
    
    print("\n⏸️  Pause de 2 secondes avant la Partie 2...")
    time.sleep(2)
    
    # Exécution Partie 2
    success2, time2 = run_script(
        "partie2_regression.py",
        "Partie 2 - Régression (Auto-MPG Dataset)"
    )
    results['Partie 2'] = {'success': success2, 'time': time2}
    
    if not success2:
        print("\n⚠️  La Partie 2 a échoué. Voulez-vous continuer vers la Partie 3? (o/n)")
        response = input().lower()
        if response != 'o':
            return
    
    print("\n⏸️  Pause de 2 secondes avant la Partie 3...")
    time.sleep(2)
    
    # Exécution Partie 3
    success3, time3 = run_script(
        "partie3_house_prices.py",
        "Partie 3 - House Prices (California Housing Dataset)"
    )
    results['Partie 3'] = {'success': success3, 'time': time3}
    
    # Résumé final
    total_end_time = time.time()
    total_elapsed = total_end_time - total_start_time
    
    print_header("RÉSUMÉ DE L'EXÉCUTION")
    
    print("📊 Résultats:")
    for partie, info in results.items():
        status = "✅ Succès" if info['success'] else "❌ Échec"
        temps = f"{info['time']:.2f}s" if info['time'] > 0 else "N/A"
        print(f"   {partie}: {status} (Durée: {temps})")
    
    print(f"\n⏱️  Temps total d'exécution: {total_elapsed:.2f} secondes ({total_elapsed/60:.2f} minutes)")
    
    # Vérification des fichiers générés
    import os
    
    print("\n📁 Fichiers générés:")
    
    # Modèles
    models = ['census.pkl', 'scaler_census.pkl', 'auto-mpg.pkl', 'scaler_auto_mpg.pkl',
              'partie3_house_prices.pkl', 'partie3_scaler.pkl']
    print("\n   Modèles:")
    for model in models:
        if os.path.exists(model):
            size = os.path.getsize(model) / 1024  # KB
            print(f"      ✓ {model} ({size:.2f} KB)")
        else:
            print(f"      ✗ {model} (non trouvé)")
    
    # Images
    images = [img for img in os.listdir('.') if img.endswith('.png')]
    print(f"\n   Graphiques: {len(images)} fichiers PNG générés")
    
    print_header("EXÉCUTION TERMINÉE")
    
    print("🎉 Félicitations! Votre TP2 est maintenant complet!")
    print("\n📋 Prochaines étapes:")
    print("   1. Consultez les graphiques PNG générés")
    print("   2. Examinez les modèles .pkl sauvegardés")
    print("   3. Préparez votre rapport PDF avec les résultats")
    print("   4. N'oubliez pas la Partie 3 (dataset personnel)!")
    print("\n✉️  Date limite: 31 Janvier 2026 à 23h59")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()
