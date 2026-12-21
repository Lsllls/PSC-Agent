// Read a saved steady, single-phase enthalpy checkpoint. No solve, relaxation, time advance or field write.
#include "fvCFD.H"
#include "fluidThermo.H"
#include "compressibleMomentumTransportModels.H"
#include "fluidThermophysicalTransportModel.H"
#include "timeSelector.H"
#include <iomanip>

using namespace Foam;

static void measure(const std::string& key, scalar v)
{
    std::cout << "AUDIT " << key << ' ' << std::setprecision(17) << v << '\n';
}
static void measure(const std::string& key, const vector& v)
{
    std::cout << "AUDIT " << key << ' ' << std::setprecision(17)
              << v.x() << ' ' << v.y() << ' ' << v.z() << '\n';
}

int main(int argc, char *argv[])
{
    timeSelector::addOptions();
    #include "setRootCase.H"
    #include "createTime.H"
    const instantList times = timeSelector::select0(runTime, args);
    if (times.size() != 1 || times[0].value() <= 0 || Pstream::parRun()) return 2;
    runTime.setTime(times[0], 0);
    #include "createMesh.H"
    autoPtr<fluidThermo> model(fluidThermo::New(mesh));
    fluidThermo& thermo = model();
    volScalarField& p = thermo.p();
    volScalarField& h = thermo.he();
    if (h.name() != "h") return 3;
    volScalarField rho(IOobject("rho",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE),mesh);
    volVectorField U(IOobject("U",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE),mesh);
    surfaceScalarField phi(IOobject("phi",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE),mesh);
    if (phi.dimensions()!=dimMass/dimTime || p.dimensions()!=dimPressure || U.dimensions()!=dimVelocity) return 4;
    autoPtr<compressible::momentumTransportModel> mom(compressible::momentumTransportModel::New(rho,U,phi,thermo));
    autoPtr<fluidThermophysicalTransportModel> heat(fluidThermophysicalTransportModel::New(mom(),thermo));
    volScalarField K("K",0.5*magSqr(U));
    const surfaceVectorField fU(fvc::flux(phi,U,"div(phi,U)"));
    const surfaceScalarField fh(fvc::flux(phi,h,"div(phi,h)"));
    const surfaceScalarField fK(fvc::flux(phi,K,"div(phi,K)"));
    const volSymmTensorField tau(mom->devTau());  // OF10 convention: negative deviatoric stress
    const surfaceScalarField q(heat->q());

    measure("nCells",mesh.nCells()); measure("time",runTime.value());
    measure("minVolume",gMin(mesh.V().field())); measure("volume",gSum(mesh.V().field()));
    forAll(mesh.boundary(), b)
    {
        const fvPatch& patch=mesh.boundary()[b];
        const std::string key="patch."+std::string(patch.name())+".";
        vector ad=Zero, pressure=Zero, visc=Zero, area=Zero;
        scalar mass=0, mi=0, mo=0, su=0, sk=0, hv=0, kv=0, qv=0, absPhi=0;
        forAll(patch,i)
        {
            const vector sf=patch.Sf()[i]; const scalar f=phi.boundaryField()[b][i];
            area+=sf; ad+=fU.boundaryField()[b][i]; pressure+=p.boundaryField()[b][i]*sf;
            visc+=sf & tau.boundaryField()[b][i]; mass+=f; absPhi+=mag(f);
            hv+=fh.boundaryField()[b][i]; kv+=fK.boundaryField()[b][i]; qv+=q.boundaryField()[b][i]*mag(sf);
            if (f<0) {mi-=f; su-=f*mag(U.boundaryField()[b][i]); sk-=f*0.5*magSqr(U.boundaryField()[b][i]);}
            else mo+=f;
        }
        measure(key+"area",area); measure(key+"advection",ad); measure(key+"pressure",pressure); measure(key+"viscous",visc);
        measure(key+"mass",mass); measure(key+"massIn",mi); measure(key+"massOut",mo); measure(key+"absPhi",absPhi);
        measure(key+"momScale",su); measure(key+"kinScale",sk); measure(key+"hAdv",hv); measure(key+"kAdv",kv); measure(key+"heat",qv);
    }
    // Evaluate the original LHS on the frozen fields; keep bounded convection corrections, separately from the face sums.
    measure("op.advU",fvc::domainIntegrate(fvm::div(phi,U) & U).value());
    measure("op.gradP",fvc::domainIntegrate(fvc::grad(p)).value());
    measure("op.visc",fvc::domainIntegrate(mom->divDevTau(U) & U).value());
    measure("op.advH",fvc::domainIntegrate(fvm::div(phi,h) & h).value());
    measure("op.advK",fvc::domainIntegrate(fvc::div(phi,K)).value());
    measure("op.heat",fvc::domainIntegrate(heat->divq(h) & h).value());
    std::cout << "AUDIT_DONE\n";
    return 0;
}
