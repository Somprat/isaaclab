#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>

#include <ocs2_core/cost/StateCost.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>

#include <humanoid_common_mpc/common/MpcRobotModelBase.h>

namespace ocs2::humanoid {

// 0.5 * weight * ||c_xy(q) - p_center(q)||^2, active at all times. c is the whole-body CoM and p_center the midpoint
// of the foot contact frames. Gauss-Newton Hessian; the base joint is translation + ZYX Euler, so v = dq.
class ComCenterCost final : public StateCost {
 public:
  ComCenterCost(const PinocchioInterface& pinocchioInterface, const MpcRobotModelBase<scalar_t>& mpcRobotModel,
                const std::vector<std::string>& contactNames, scalar_t weight)
      : pinocchioInterface_(pinocchioInterface), mpcRobotModel_(&mpcRobotModel), weight_(weight) {
    const auto& model = pinocchioInterface_.getModel();
    for (const auto& name : contactNames) {
      contactFrames_.push_back(model.getFrameId(name));
      if (contactFrames_.back() >= static_cast<pinocchio::FrameIndex>(model.nframes))
        throw std::runtime_error("Frame not in MPC model: " + name);
    }
    if (contactFrames_.empty()) throw std::runtime_error("ComCenterCost requires contact frames.");
    if (model.nq != model.nv) throw std::runtime_error("ComCenterCost requires nq == nv.");
  }
  ComCenterCost* clone() const override { return new ComCenterCost(*this); }

  scalar_t getValue(scalar_t, const vector_t& state, const TargetTrajectories&, const PreComputation&) const override {
    const auto& model = pinocchioInterface_.getModel();
    auto& data = pinocchioInterface_.getData();
    pinocchio::centerOfMass(model, data, mpcRobotModel_->getGeneralizedCoordinates(state), false);  // also runs FK
    return 0.5 * weight_ * error().squaredNorm();
  }

  ScalarFunctionQuadraticApproximation getQuadraticApproximation(scalar_t, const vector_t& state, const TargetTrajectories&,
                                                                 const PreComputation&) const override {
    const auto& model = pinocchioInterface_.getModel();
    auto& data = pinocchioInterface_.getData();
    const vector_t q = mpcRobotModel_->getGeneralizedCoordinates(state);
    matrix_t jacobian = pinocchio::jacobianCenterOfMass(model, data, q, false).topRows<2>();
    pinocchio::computeJointJacobians(model, data, q);
    const vector2_t e = error();
    for (const auto id : contactFrames_) {
      matrix_t frameJacobian = matrix_t::Zero(6, model.nv);
      pinocchio::getFrameJacobian(model, data, id, pinocchio::LOCAL_WORLD_ALIGNED, frameJacobian);
      jacobian -= frameJacobian.topRows<2>() / static_cast<scalar_t>(contactFrames_.size());
    }
    ScalarFunctionQuadraticApproximation approximation(state.size(), 0);
    approximation.f = 0.5 * weight_ * e.squaredNorm();
    approximation.dfdx.setZero();
    approximation.dfdx.tail(q.size()) = weight_ * jacobian.transpose() * e;
    approximation.dfdxx.setZero();
    approximation.dfdxx.bottomRightCorner(q.size(), q.size()) = weight_ * jacobian.transpose() * jacobian;
    return approximation;
  }

 private:
  ComCenterCost(const ComCenterCost& other) = default;

  // c_xy - p_center for the CoM and joint placements currently in data.
  vector2_t error() const {
    const auto& model = pinocchioInterface_.getModel();
    auto& data = pinocchioInterface_.getData();
    vector2_t center = vector2_t::Zero();
    for (const auto id : contactFrames_) center += pinocchio::updateFramePlacement(model, data, id).translation().head<2>();
    return data.com[0].head<2>() - center / static_cast<scalar_t>(contactFrames_.size());
  }

  mutable PinocchioInterface pinocchioInterface_;
  const MpcRobotModelBase<scalar_t>* mpcRobotModel_;
  std::vector<pinocchio::FrameIndex> contactFrames_;
  scalar_t weight_;
};

}  // namespace ocs2::humanoid
