<?php
/*
 * Crée (ou met à jour) l'utilisateur Dolibarr "assistant-ia" en LECTURE SEULE
 * et lui génère une nouvelle clé API. Exécuté dans le conteneur web :
 *   docker compose exec -T web php < create-ai-user.php
 * Affiche uniquement la clé API sur la sortie standard.
 */
if (PHP_SAPI !== 'cli') {
    exit(1);
}
define('NOSESSION', 1);
define('NOREQUIREMENU', 1);
define('NOREQUIREHTML', 1);
define('NOREQUIREAJAX', 1);
define('NOLOGIN', 1);
chdir('/var/www/html');
require '/var/www/html/master.inc.php';
require_once DOL_DOCUMENT_ROOT.'/user/class/user.class.php';
require_once DOL_DOCUMENT_ROOT.'/core/lib/security2.lib.php';

function fail($msg)
{
    fwrite(STDERR, "ERREUR : $msg\n");
    exit(1);
}

$login = 'assistant-ia';
$admin = new User($db);
if ($admin->fetch(0, 'admin') <= 0) {
    fail("utilisateur admin introuvable");
}
$admin->loadRights();

$user = new User($db);
$res = $user->fetch(0, $login);
if ($res < 0) {
    fail($user->error);
}
if ($res == 0) {
    $user->login = $login;
    $user->lastname = 'Assistant IA';
    $user->firstname = '';
    $user->admin = 0;
    $user->entity = 1;
    $user->statut = 1;
    $user->status = 1;
    if ($user->create($admin) <= 0) {
        fail('création utilisateur : '.$user->error.' '.implode(', ', $user->errors));
    }
    // Mot de passe aléatoire jamais affiché : ce compte sert uniquement à l'API.
    $user->setPassword($admin, bin2hex(random_bytes(24)));
}

// Droits : uniquement la LECTURE des modules utiles à la boutique.
$modules = array('banque', 'categorie', 'commande', 'facture', 'fournisseur', 'produit', 'societe', 'stock', 'takepos');
$sql = "SELECT id FROM ".MAIN_DB_PREFIX."rights_def WHERE module IN ('".implode("','", $modules)."')";
$sql .= " AND (perms IN ('lire','read') OR subperms IN ('lire','read'))";
$resql = $db->query($sql);
if (!$resql) {
    fail($db->lasterror());
}
while ($obj = $db->fetch_object($resql)) {
    $user->addrights((int) $obj->id);
}

// Nouvelle clé API, stockée chiffrée comme le fait Dolibarr.
$token = bin2hex(random_bytes(20));
$sql = "UPDATE ".MAIN_DB_PREFIX."user SET api_key = '".$db->escape(dolEncrypt($token, '', '', 'dolibarr'))."'";
$sql .= " WHERE rowid = ".((int) $user->id);
if (!$db->query($sql)) {
    fail($db->lasterror());
}
echo $token;
